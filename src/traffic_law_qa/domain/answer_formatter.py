"""Pure domain formatter rendering grounded Vietnamese legal citations."""

from collections.abc import Mapping, Sequence

from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.value_objects import QueryClass


class LegalAnswerFormatter:
    """Formats retrieved provisions into deterministic citations or LLM context."""

    def __init__(self, no_chunks_message: str, max_direct_chunks: int = 3) -> None:
        self._no_chunks_message = no_chunks_message
        self._max_direct_chunks = max_direct_chunks

    @staticmethod
    def format_citation(chunk: RetrievedChunk) -> str:
        """Render canonical citation string from provision metadata."""
        clause_part = f" Khoản {chunk.khoan_so}" if chunk.khoan_so else ""
        return f"Điều {chunk.dieu_so}{clause_part} — {chunk.so_hieu}"

    def format_direct_answer(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        query_class: QueryClass,
    ) -> Answer:
        """Build a direct extractive answer from top retrieved chunks."""
        if not chunks:
            return Answer(query=query, answer=self._no_chunks_message, query_class=query_class)

        lines: list[str] = []
        citations: list[str] = []
        for chunk in chunks[: self._max_direct_chunks]:
            reference = self.format_citation(chunk)
            if reference not in citations:
                citations.append(reference)
            body = chunk.text or chunk.text_preview
            fine = ""
            if chunk.muc_phat_tu and chunk.muc_phat_den:
                fine = f"phạt từ {chunk.muc_phat_tu:,} đến {chunk.muc_phat_den:,} VND\n  "
            lines.append(f"• {reference}: {fine}{body}")
        return Answer(
            query=query,
            answer="\n".join(lines),
            query_class=query_class,
            citations=tuple(citations),
        )

    @classmethod
    def build_synthesis_context(
        cls,
        relevant_chunks: Mapping[str, Sequence[RetrievedChunk]],
    ) -> tuple[str, tuple[str, ...]]:
        """Assemble grounded legal context block for complex multi-clause synthesis."""
        parts: list[str] = []
        citations: list[str] = []
        for sub_question, chunks in relevant_chunks.items():
            if not chunks:
                parts.append(f"[Câu hỏi: {sub_question}]\nKhông tìm thấy thông tin.\n")
                continue
            parts.append(f"[Câu hỏi: {sub_question}]")
            for chunk in chunks:
                ref = cls.format_citation(chunk)
                if ref not in citations:
                    citations.append(ref)
                fine_suffix = ""
                if chunk.muc_phat_tu and chunk.muc_phat_den:
                    fine_suffix = f" | {chunk.muc_phat_tu:,}–{chunk.muc_phat_den:,} VND"
                body = chunk.text or chunk.text_preview
                parts.append(f"  [{ref}{fine_suffix}]\n  {body}")
            parts.append("")
        return "\n".join(parts), tuple(citations)
