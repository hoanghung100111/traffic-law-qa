"""Application use case orchestrating bounded multi-step legal agent synthesis."""

from collections.abc import Iterator, Mapping

from traffic_law_qa.domain.agent_workflow import AgentWorkflowRules
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.value_objects import QueryClass
from traffic_law_qa.ports.llm_port import TextGenerationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort


class RunLegalAgentUseCase:
    """Executes decompose, retrieve, grade, rewrite, synthesize steps with strict bounds."""

    def __init__(
        self,
        text_model: TextGenerationPort,
        retriever: ChunkRetrievalPort,
        prompts: Mapping[str, str],
        insufficient_evidence_answer: str,
        max_sub_questions: int = 4,
        max_rewrites: int = 2,
        top_k_per_question: int = 5,
    ) -> None:
        self._model = text_model
        self._retriever = retriever
        self._prompts = dict(prompts)
        self._insufficient_message = insufficient_evidence_answer
        self._max_sub_questions = max_sub_questions
        self._max_rewrites = max_rewrites
        self._top_k = top_k_per_question

    def answer_complex_query(self, query: str) -> Answer:
        """Answer a multi-provision legal question grounded strictly on retrieved evidence."""
        cleaned = query.strip()
        if not cleaned:
            raise ValidationError("Query cannot be empty")

        sub_questions = self._decompose(cleaned)
        retrieved: dict[str, list[RetrievedChunk]] = {}
        relevant: dict[str, list[RetrievedChunk]] = {}
        rewrite_counts: dict[str, int] = {}

        while True:
            for question in sub_questions:
                if question not in retrieved:
                    result = self._retriever.retrieve(question, top_k=self._top_k)
                    retrieved[question] = list(result.results)

            active = AgentWorkflowRules.active_retrievals(sub_questions, retrieved)
            relevant, needs_rewrite = self._grade_all(active)
            actionable = [
                question
                for question in needs_rewrite
                if rewrite_counts.get(question, 0) < self._max_rewrites
            ]
            if not actionable:
                break
            for old_question in actionable:
                rewritten = self._rewrite_question(old_question)
                sub_questions, rewrite_counts = AgentWorkflowRules.record_rewrite(
                    sub_questions,
                    rewrite_counts,
                    old_question,
                    rewritten,
                )

        if not AgentWorkflowRules.has_evidence(relevant):
            return Answer(
                query=cleaned,
                answer=self._insufficient_message,
                query_class=QueryClass.COMPLEX_LEGAL,
                citations=(),
            )

        context, citations = LegalAnswerFormatter.build_synthesis_context(relevant)
        prompt = (
            f"{self._prompts['synthesizer']}\n\n"
            f"Câu hỏi: {cleaned}\n\n"
            f"Văn bản pháp luật:\n{context}\n\n"
            "Trả lời:"
        )
        synthesized = self._model.generate(prompt)
        return Answer(
            query=cleaned,
            answer=synthesized,
            query_class=QueryClass.COMPLEX_LEGAL,
            citations=citations,
        )

    def stream_complex_query(
        self,
        query: str,
    ) -> tuple[tuple[str, ...], tuple[RetrievedChunk, ...], Iterator[str]]:
        """Stream synthesized answer tokens after bounded evidence retrieval completes."""
        ans = self.answer_complex_query(query)
        return ans.citations, (), iter((ans.answer,))

    def _decompose(self, query: str) -> list[str]:
        prompt = f"{self._prompts['decomposer']}\n\nCâu hỏi gốc: {query}"
        try:
            raw = self._model.generate(prompt)
            return AgentWorkflowRules.parse_sub_questions(raw, limit=self._max_sub_questions)
        except ValidationError:
            return [query]

    def _grade_all(
        self,
        active: Mapping[str, list[RetrievedChunk]],
    ) -> tuple[dict[str, list[RetrievedChunk]], list[str]]:
        relevant: dict[str, list[RetrievedChunk]] = {}
        needs_rewrite: list[str] = []
        for question, chunks in active.items():
            if not chunks:
                relevant[question] = []
                needs_rewrite.append(question)
                continue
            numbered = "\n".join(
                f"[{idx}] {chunk.text or chunk.text_preview}"
                for idx, chunk in enumerate(chunks, start=1)
            )
            prompt = f"{self._prompts['grader']}\n\nCâu hỏi: {question}\n\nCác đoạn:\n{numbered}"
            try:
                decisions = AgentWorkflowRules.parse_grades(
                    self._model.generate(prompt),
                    expected_count=len(chunks),
                )
            except ValidationError:
                decisions = [True for _ in chunks]
            kept = [chunk for chunk, keep in zip(chunks, decisions, strict=True) if keep]
            relevant[question] = kept
            if not kept:
                needs_rewrite.append(question)
        return relevant, needs_rewrite

    def _rewrite_question(self, question: str) -> str:
        prompt = f"{self._prompts['rewriter']}\n\nCâu hỏi cần viết lại: {question}"
        rewritten = self._model.generate(prompt).strip()
        return rewritten if rewritten else question
