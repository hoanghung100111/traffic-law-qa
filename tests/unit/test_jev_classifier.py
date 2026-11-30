"""Tests for Jev's HTTP contract, routing, and fallback behavior."""

import json
from unittest.mock import Mock

import httpx
import pytest

from traffic_law_qa.adapters.llm.jev_classifier_adapter import JevClassifierAdapter
from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.domain.entities import Answer
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty


@pytest.mark.parametrize(
    ("label", "query_class", "difficulty"),
    [
        ("easy", QueryClass.SIMPLE_LEGAL, QueryDifficulty.EASY),
        ("medium", QueryClass.COMPLEX_LEGAL, QueryDifficulty.MEDIUM),
        ("hard", QueryClass.COMPLEX_LEGAL, QueryDifficulty.HARD),
        ("out_of_scope", QueryClass.OUT_OF_SCOPE, None),
    ],
)
def test_jev_contract_and_routing(label, query_class, difficulty):
    def handle(request):
        assert request.url == "https://api.typesafe.ai/v1/systemone"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["state"] == "Câu hỏi giao thông"
        assert set(body["questions"]["classification"]["criteria"]) == {
            "easy",
            "medium",
            "hard",
            "out_of_scope",
        }
        return httpx.Response(
            200,
            json={
                "answers": {
                    "classification": {
                        "type": "choice",
                        "choice": label,
                        "confidence": 0.95,
                    }
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        classifier = JevClassifierAdapter(client, "test-key", "jev-latest", 2, 0.7)
        decision = classifier.classify("Câu hỏi giao thông")
    assert decision is not None
    assert decision.query_class == query_class
    assert decision.difficulty == difficulty


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(
            200,
            json={
                "answers": {
                    "classification": {
                        "type": "choice",
                        "choice": "easy",
                        "confidence": 0.2,
                    }
                }
            },
        ),
        httpx.Response(200, json={"answers": {}}),
    ],
)
def test_jev_failures_return_none(response):
    with httpx.Client(transport=httpx.MockTransport(lambda request: response)) as client:
        assert JevClassifierAdapter(client, "key", "jev-latest", 2, 0.7).classify("x") is None


def test_use_case_routes_jev_and_falls_back():
    local = Mock()
    local.classify_by_keywords.return_value = QueryClass.SIMPLE_LEGAL
    retriever = Mock()
    retriever.retrieve.return_value.results = (Mock(),)
    agent = Mock()
    agent.answer_complex_query.return_value = Answer("q", "answer", QueryClass.COMPLEX_LEGAL)
    jev = Mock()
    from traffic_law_qa.ports.query_classification_port import QueryClassification

    jev.classify.side_effect = [
        QueryClassification(QueryClass.COMPLEX_LEGAL, QueryDifficulty.MEDIUM),
        None,
    ]
    formatter = Mock()
    formatter.format_direct_answer.return_value = Answer("q", "direct", QueryClass.SIMPLE_LEGAL)
    use_case = AnswerQueryUseCase(
        cache=Mock(),
        classifier=local,
        dense_embedder=Mock(),
        retriever=retriever,
        legal_agent=agent,
        formatter=formatter,
        out_of_scope_answer="outside",
        jev_classifier=jev,
    )
    first = use_case.execute("q", use_cache=False)
    assert first.difficulty == QueryDifficulty.MEDIUM
    agent.answer_complex_query.assert_called_once_with("q")
    second = use_case.execute("q", use_cache=False)
    assert second.query_class == QueryClass.SIMPLE_LEGAL
    assert second.difficulty is None
    local.classify_by_keywords.assert_called_once_with("q")
