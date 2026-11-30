import json
import unittest
from unittest.mock import Mock, patch

from services.gateway.cache import SemanticCache
from eval.run_eval import evaluate_case


class CacheTests(unittest.TestCase):
    def test_exact_questions_do_not_share_entries(self):
        with patch("services.gateway.cache.redis.from_url") as factory:
            store = {}
            client = factory.return_value
            client.setex.side_effect = lambda key, ttl, value: store.update({key: value})
            client.get.side_effect = store.get
            cache = SemanticCache()
            cache.set("Mức phạt ô tô?", {"answer": "ô tô"})
            self.assertEqual(cache.get("Mức phạt ô tô?"), {"answer": "ô tô"})
            self.assertIsNone(cache.get("Mức phạt xe máy?"))

    def test_corrupt_entry_is_not_a_valid_response(self):
        with patch("services.gateway.cache.redis.from_url") as factory:
            factory.return_value.get.return_value = "not-json"
            with self.assertRaises(json.JSONDecodeError):
                SemanticCache().get("query")


class EvaluationTests(unittest.TestCase):
    def test_article_match_is_case_insensitive(self):
        case = {"id": "1", "query": "q", "path": "simple_legal", "expected_dieu": [5]}
        response = {"query_class": "simple_legal", "citations": ["Điều 5 — 168"]}
        self.assertTrue(evaluate_case(case, response)["dieu_found"])


if __name__ == "__main__":
    unittest.main()
