"""Abstract port contracts for LLM prompt completion or multi-step synthesis."""

from typing import Protocol

from traffic_law_qa.domain.entities import Answer


class TextGenerationPort(Protocol):
    """Generates completion text for a single grounded prompt."""

    def generate(self, prompt: str) -> str: ...


class LegalAgentPort(Protocol):
    """Synthesizes complex multi-provision legal answers with citations."""

    def answer_complex_query(self, query: str) -> Answer: ...
