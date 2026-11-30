"""TypeSafe Jev classification with a bounded timeout plus local fallback."""

import logging
import math

import httpx

from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty
from traffic_law_qa.ports.query_classification_port import QueryClassification

logger = logging.getLogger(__name__)


class JevClassifierAdapter:
    def __init__(
        self, client: httpx.Client, api_key: str, model: str, timeout: float, min_confidence: float
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._min_confidence = min_confidence

    def classify(self, query: str) -> QueryClassification | None:
        payload = {
            "model": self._model,
            "state": query,
            "questions": {
                "classification": {
                    "type": "choice",
                    "instructions": (
                        "Classify the Vietnamese question by traffic law scope "
                        "and reasoning difficulty."
                    ),
                    "criteria": {
                        "out_of_scope": "Unrelated to Vietnamese road traffic law.",
                        "easy": "Traffic law question answerable by looking up one specific rule.",
                        "medium": "Traffic law question comparing rules or conditions.",
                        "hard": (
                            "Traffic law scenario requiring substantial multi-step reasoning, "
                            "multiple violations or exceptions."
                        ),
                    },
                }
            },
        }
        try:
            response = self._client.post(
                "https://api.typesafe.ai/v1/systemone",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
            response.raise_for_status()
            result = response.json()["answers"]["classification"]
            choice = result["choice"]
            confidence = result["confidence"]
            if (
                result["type"] != "choice"
                or isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
                or confidence < self._min_confidence
            ):
                return None
            if choice == "out_of_scope":
                return QueryClassification(QueryClass.OUT_OF_SCOPE, None)
            difficulty = QueryDifficulty(choice)
            query_class = (
                QueryClass.SIMPLE_LEGAL
                if difficulty == QueryDifficulty.EASY
                else QueryClass.COMPLEX_LEGAL
            )
            return QueryClassification(query_class, difficulty)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            logger.warning("Jev classification unavailable; using local classifier")
            return None
