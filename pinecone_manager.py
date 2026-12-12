"""Память Telegram-бота и ручная проверка подключения к Pinecone."""

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pinecone import DenseVectorField, Pinecone
from pinecone.errors import NotFoundError, PineconeError

load_dotenv(Path(__file__).with_name(".env"))

PROXYAPI_URL = "https://api.proxyapi.ru/v1"
DIMENSION = 1536
SIMILARITY_THRESHOLD = 0.70
logger = logging.getLogger(__name__)


def required_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Заполните поле {name} в .env")
    return value


def proxy_client() -> tuple[OpenAI, str]:
    api_key = required_setting("PROXYAPI_API_KEY")
    url = os.getenv("PROXYAPI_BASE_URL", "").strip().rstrip("/") or PROXYAPI_URL
    prefix = "openai/" if url == PROXYAPI_URL else ""
    client = OpenAI(api_key=api_key, base_url=url, timeout=30, max_retries=2)
    return client, prefix


@dataclass(frozen=True)
class MemoryResult:
    action: str
    record_id: str
    score: float | None
    context: list[str]


@dataclass(frozen=True)
class Match:
    id: str
    score: float
    text: str | None


class PineconeManager:
    def __init__(
        self,
        index,
        client: OpenAI,
        model_prefix: str = "",
        threshold: float = SIMILARITY_THRESHOLD,
        *,
        vector_field: str | None = None,
    ):
        if not 0 < threshold <= 1:
            raise ValueError("Порог сходства должен быть больше 0 и не выше 1.")
        self.index = index
        self.client = client
        self.model = model_prefix + "text-embedding-3-small"
        self.threshold = threshold
        self.vector_field = vector_field

    @classmethod
    def connect(cls, client: OpenAI, model_prefix: str = "") -> "PineconeManager":
        api_key = required_setting("PINECONE_API_KEY")
        name = required_setting("PINECONE_INDEX_NAME")
        pc = Pinecone(api_key=api_key)
        description = pc.indexes.describe(name)
        if not description.status.ready or not description.host:
            raise RuntimeError("Индекс Pinecone ещё не готов.")
        # Индекс со встроенной моделью тоже может показывать 1536 и cosine,
        # но в него нельзя передать готовые векторы от ProxyAPI.
        fields = description.schema.fields
        dense = [name for name, field in fields.items() if isinstance(field, DenseVectorField)]
        if len(dense) != 1 or any(getattr(field, "embed", None) for field in fields.values()):
            raise ValueError("Для векторов ProxyAPI нужен один dense_vector без встроенной модели Pinecone.")
        field_name = dense[0]
        field = fields[field_name]
        if field.metric != "cosine" or field.dimension != DIMENSION:
            raise ValueError(
                f"Нужен векторный индекс Pinecone с метрикой cosine и размерностью {DIMENSION}."
            )
        index = pc.index(host=description.host)
        index.describe_index_stats()
        logger.info("Подключение к Pinecone установлено, индекс %s", name)
        # В старых индексах вектор хранится в служебном поле _dense.
        return cls(index, client, model_prefix, vector_field=None if field_name == "_dense" else field_name)

    def search(self, namespace: str, vector: list[float], top_k: int = 5) -> list[Match]:
        if self.vector_field:
            response = self.index.documents.search(
                namespace=namespace,
                score_by=[{"type": "dense_vector", "field": self.vector_field, "values": vector}],
                top_k=top_k,
                include_fields=["text"],
            )
            return [Match(doc.id, doc.score, doc.get("text")) for doc in response.matches]
        response = self.index.query(
            namespace=namespace, vector=vector, top_k=top_k, include_metadata=True
        )
        return [Match(row.id, row.score, (row.metadata or {}).get("text")) for row in response.matches]

    def _upsert(self, namespace: str, record_id: str, vector: list[float], metadata: dict) -> None:
        if self.vector_field:
            self.index.documents.upsert(
                namespace=namespace,
                documents=[{"_id": record_id, self.vector_field: vector, **metadata}],
            )
        else:
            self.index.upsert(
                namespace=namespace,
                vectors=[{"id": record_id, "values": vector, "metadata": metadata}],
            )

    def create_embedding(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.model, input=text, encoding_format="float"
        )
        vector = response.data[0].embedding
        if len(vector) != DIMENSION:
            raise ValueError(f"Размерность эмбеддинга {len(vector)}, ожидалось {DIMENSION}.")
        return vector

    def remember(
        self,
        namespace: str,
        text: str,
        *,
        first_name: str | None = None,
        last_name: str | None = None,
    ) -> MemoryResult:
        """Получить прошлые реплики пользователя и сохранить его новое сообщение."""
        if not namespace.strip() or not text.strip():
            raise ValueError("Для записи необходимы пространство имён и текст.")
        vector = self.create_embedding(text)
        matches = self.search(namespace, vector)
        nearest = matches[0] if matches else None
        score = nearest.score if nearest else None
        action = "inserted"
        record_id = uuid4().hex
        if nearest and score >= self.threshold:
            record_id = nearest.id
            action = "skipped" if nearest.text == text else "updated"

        # Устаревший вариант обновлённой записи не нужен в контексте ответа.
        context = [
            match.text
            for match in matches
            if match.id != record_id and match.text
        ]
        if action != "skipped":
            metadata = {"text": text}
            if first_name:
                metadata["first_name"] = first_name
            if last_name:
                metadata["last_name"] = last_name
            self._upsert(namespace, record_id, vector, metadata)
        logger.info(
            "action: %s | cosine: %s | threshold: %.2f",
            action,
            f"{score:.4f}" if score is not None else "n/a",
            self.threshold,
        )
        return MemoryResult(action, record_id, score, context)


def wait_for_record(manager: PineconeManager, namespace: str, record_id: str, text: str) -> None:
    """Дождаться появления нужной версии записи в поиске Pinecone."""
    vector = manager.create_embedding(text)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        matches = manager.search(namespace, vector, top_k=1)
        if matches:
            match = matches[0]
            if match.id == record_id and match.text == text:
                return
        time.sleep(0.5)
    raise TimeoutError("Запись не появилась в поиске за 30 секунд.")


def manual_test(manager: PineconeManager) -> None:
    namespace = "check-" + uuid4().hex
    first_text = "Хочу на Марс"
    second_text = "Я полечу на Марс"
    try:
        first = manager.remember(namespace, first_text)
        wait_for_record(manager, namespace, first.record_id, first_text)
        second = manager.remember(namespace, second_text)
        if first.action != "inserted" or second.action not in {"updated", "skipped"}:
            raise RuntimeError("Фразы не объединены. Сверьте cosine с порогом в журнале.")
        if first.record_id != second.record_id:
            raise RuntimeError("При обновлении изменился ID записи.")
        expected = second_text if second.action == "updated" else first_text
        wait_for_record(manager, namespace, second.record_id, expected)
        logger.info("Проверка пройдена. Обе фразы относятся к одной записи.")
    finally:
        try:
            manager.index.namespaces.delete(name=namespace)
        except NotFoundError:
            pass
        logger.info("Временная область %s очищена.", namespace)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        ai, prefix = proxy_client()
        manual_test(PineconeManager.connect(ai, prefix))
    except (ValueError, RuntimeError, TimeoutError) as error:
        raise SystemExit(str(error)) from None
    except (OpenAIError, PineconeError) as error:
        raise SystemExit(f"Ошибка API ({type(error).__name__}). Проверьте ключи, адрес и индекс.") from None
