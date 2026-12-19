"""Abstract port contracts for LLM prompt completion or token streaming."""

from collections.abc import Iterator
from typing import Protocol

from traffic_law_qa.domain.entities import Answer, RetrievedChunk


class TextGenerationPort(Protocol):
    """Generates completion text or incremental token streams for grounded prompts."""

    def generate(self, prompt: str) -> str: ...

    def generate_stream(self, prompt: str) -> Iterator[str]: ...


class LegalAgentPort(Protocol):
    """Synthesizes complex multi-provision legal answers with verified citations."""

    def answer_complex_query(self, query: str) -> Answer: ...

    def stream_complex_query(
        self,
        query: str,
    ) -> tuple[tuple[str, ...], tuple[RetrievedChunk, ...], Iterator[str]]: ...
