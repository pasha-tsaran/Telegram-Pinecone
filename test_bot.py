"""Проверки обработчика и порога без запросов к внешним сервисам."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pinecone import DenseVectorField
from telebot import types

from bot import create_bot
from pinecone_manager import DIMENSION, SIMILARITY_THRESHOLD, PineconeManager, proxy_client


class ProxyAPITest(unittest.TestCase):
    def test_proxy_settings(self):
        for setting, url, prefix in [
            ("", "https://api.proxyapi.ru/v1", "openai/"),
            ("https://api.proxyapi.ru/openai/v1/", "https://api.proxyapi.ru/openai/v1", ""),
        ]:
            config = {"PROXYAPI_API_KEY": "test-key", "PROXYAPI_BASE_URL": setting}
            with self.subTest(setting=setting), patch.dict(os.environ, config, clear=True):
                with patch("pinecone_manager.OpenAI") as sdk:
                    _, actual_prefix = proxy_client()
                    self.assertEqual(sdk.call_args.kwargs["base_url"], url)
                    self.assertEqual(sdk.call_args.kwargs["api_key"], "test-key")
                    self.assertEqual(actual_prefix, prefix)


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.index = Mock()
        self.client = Mock()
        self.client.embeddings.create.return_value.data = [
            SimpleNamespace(embedding=[1.0] + [0.0] * (DIMENSION - 1))
        ]
        self.memory = PineconeManager(self.index, self.client)
        self.index.query.return_value.matches = []

    def test_threshold(self):
        for score, text, action in [
            (SIMILARITY_THRESHOLD - 0.01, "Я люблю пиццу", "inserted"),
            (SIMILARITY_THRESHOLD, "Я полечу на Марс", "updated"),
            (1.0, "Хочу на Марс", "skipped"),
        ]:
            with self.subTest(action=action):
                self.index.upsert.reset_mock()
                self.index.query.return_value.matches = [
                    SimpleNamespace(id="old", score=score, metadata={"text": "Хочу на Марс"})
                ]
                result = self.memory.remember("telegram-1", text)
                self.assertEqual(result.action, action)
                if action == "skipped":
                    self.index.upsert.assert_not_called()
                    continue
                stored = self.index.upsert.call_args.kwargs["vectors"][0]
                self.assertEqual(stored["metadata"], {"text": text})
                self.assertEqual(stored["id"] == "old", action == "updated")

    def test_document_index_with_proxy_vectors(self):
        settings = {"PINECONE_API_KEY": "test-key", "PINECONE_INDEX_NAME": "test"}
        with patch.dict(os.environ, settings), patch("pinecone_manager.Pinecone") as sdk:
            pc = sdk.return_value
            pc.index.return_value = self.index
            schema = pc.indexes.describe.return_value.schema
            schema.fields = {"embedding": DenseVectorField(dimension=DIMENSION, metric="cosine")}
            memory = PineconeManager.connect(self.client)

        docs = self.index.documents
        docs.search.return_value.matches = []
        first = memory.remember("telegram-42", "Хочу на Марс", first_name="Иван")
        entry = docs.upsert.call_args.kwargs["documents"][0]
        self.assertEqual(set(entry), {"_id", "embedding", "text", "first_name"})
        self.assertEqual(entry["first_name"], "Иван")
        self.assertEqual(len(entry["embedding"]), DIMENSION)
        query = docs.search.call_args.kwargs["score_by"][0]
        self.assertEqual(query, {"type": "dense_vector", "field": "embedding", "values": entry["embedding"]})

        match = Mock(id=first.record_id, score=0.75)
        match.get.return_value = entry["text"]
        docs.search.return_value.matches = [match]
        second = memory.remember("telegram-42", "Я полечу на Марс")
        self.assertEqual(second.action, "updated")
        self.assertEqual(docs.upsert.call_args.kwargs["documents"][0]["_id"], first.record_id)
        match.get.return_value = "Я полечу на Марс"
        third = memory.remember("telegram-42", "Я полечу на Марс")
        self.assertEqual(third.action, "skipped")
        self.assertEqual(docs.upsert.call_count, 2)

    def test_rejects_integrated_embedding(self):
        settings = {"PINECONE_API_KEY": "test-key", "PINECONE_INDEX_NAME": "test"}
        with patch.dict(os.environ, settings), patch("pinecone_manager.Pinecone") as sdk:
            pc = sdk.return_value
            pc.indexes.describe.return_value.schema.fields = {"body": Mock(embed=Mock())}
            with self.assertRaisesRegex(ValueError, "dense_vector"):
                PineconeManager.connect(self.client)
            pc.index.assert_not_called()

    def test_private_messages_without_names(self):
        bot = create_bot("123:test", self.memory, "gpt-4o-mini")
        self.client.chat.completions.create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="Ответ бота"))
        ]
        with patch.object(bot, "send_message") as send:
            for uid in (42, 43):
                message = types.Message.de_json({
                    "message_id": uid,
                    "date": 1700000000,
                    "from": {"id": uid, "is_bot": False, "first_name": None},
                    "chat": {"id": uid, "type": "private"},
                    "text": "Хочу на Марс",
                })
                bot.process_new_messages([message])
                send.assert_called_with(uid, "Ответ бота")
                query = self.index.query.call_args.kwargs
                saved = self.index.upsert.call_args.kwargs
                self.assertEqual(query["namespace"], f"telegram-{uid}")
                self.assertEqual(saved["namespace"], query["namespace"])
                self.assertEqual(saved["vectors"][0]["metadata"], {"text": "Хочу на Марс"})


if __name__ == "__main__":
    unittest.main()
