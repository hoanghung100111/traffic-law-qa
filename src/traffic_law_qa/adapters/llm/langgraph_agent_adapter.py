"""LangGraph state-machine adapter with shared pool, true streaming, legal verification."""

import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from traffic_law_qa.domain.agent_workflow import AgentWorkflowRules
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.legal_answer_verifier import LegalAnswerVerifier
from traffic_law_qa.domain.value_objects import QueryClass, QueryDifficulty
from traffic_law_qa.ports.llm_port import TextGenerationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort


class _GraphState(TypedDict):
    query: str
    sub_questions: list[str]
    retrieved_chunks: dict[str, list[RetrievedChunk]]
    relevant_chunks: dict[str, list[RetrievedChunk]]
    needs_rewrite: list[str]
    rewrite_counts: dict[str, int]
    answer: str
    citations: tuple[str, ...]


def _initial_state(query: str) -> _GraphState:
    cleaned = query.strip()
    if not cleaned:
        raise ValidationError("Query cannot be empty")
    return {
        "query": cleaned,
        "sub_questions": [],
        "retrieved_chunks": {},
        "relevant_chunks": {},
        "needs_rewrite": [],
        "rewrite_counts": {},
        "answer": "",
        "citations": (),
    }


class LangGraphAgentAdapter:
    """Executes parallel retrieval with deterministic split, score grading, streaming."""

    def __init__(
        self,
        text_model: TextGenerationPort,
        retriever: ChunkRetrievalPort,
        prompts: Mapping[str, str],
        insufficient_evidence_answer: str,
        max_sub_questions: int = 4,
        max_rewrites: int = 2,
        top_k_per_question: int = 5,
        deterministic_decompose: bool = False,
        score_grader_threshold: float | None = None,
        max_context_tokens: int = 2400,
    ) -> None:
        self._model = text_model
        self._retriever = retriever
        self._prompts = dict(prompts)
        self._insufficient = insufficient_evidence_answer
        self._max_sub = max_sub_questions
        self._max_rewrites = max_rewrites
        self._top_k = top_k_per_question
        self._det_decompose = deterministic_decompose
        self._score_threshold = score_grader_threshold
        self._max_ctx_tokens = max_context_tokens
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-agent")
        self._compiled: Any = self._build_graph()

    def close(self) -> None:
        """Shut down shared retrieval worker pool cleanly."""
        self._pool.shutdown(wait=False)

    def answer_complex_query(self, query: str) -> Answer:
        """Invoke compiled LangGraph state machine returning a grounded Answer."""
        initial = _initial_state(query)
        final: _GraphState = self._compiled.invoke(initial)
        return Answer(
            query=initial["query"],
            answer=final["answer"],
            query_class=QueryClass.COMPLEX_LEGAL,
            citations=tuple(final["citations"]),
        )

    def prepare_complex_synthesis(
        self,
        query: str,
    ) -> tuple[tuple[str, ...], tuple[RetrievedChunk, ...], str | None]:
        """Resolve sub-questions, retrieve, grade, and build prefix-cached synthesis prompt."""
        state = _initial_state(query)
        state = self._node_decompose(state)
        while True:
            state = self._node_retrieve(state)
            state = self._node_grade(state)
            if self._route_after_grade(state) == "rewrite":
                state = self._node_rewrite(state)
            else:
                break

        if not AgentWorkflowRules.has_evidence(state["relevant_chunks"]):
            return (), (), None

        flat = tuple(c for group in state["relevant_chunks"].values() for c in group)
        context, citations = LegalAnswerVerifier.build_budgeted_synthesis_context(
            state["relevant_chunks"],
            difficulty=QueryDifficulty.HARD,
            max_input_tokens=self._max_ctx_tokens,
        )
        prompt = LegalAnswerVerifier.build_prefix_cached_prompt(
            self._prompts["synthesizer"],
            context,
            state["query"],
        )
        return citations, flat, prompt

    def stream_complex_query(
        self,
        query: str,
    ) -> tuple[tuple[str, ...], tuple[RetrievedChunk, ...], Iterator[str]]:
        """Resolve evidence synchronously then return verified citations plus live token stream."""
        citations, flat, prompt = self.prepare_complex_synthesis(query)
        if prompt is None:
            return (), (), iter((self._insufficient,))
        return citations, flat, self._model.generate_stream(prompt)

    async def stream_complex_query_async(
        self,
        query: str,
    ) -> tuple[tuple[str, ...], tuple[RetrievedChunk, ...], AsyncIterator[str]]:
        """Resolve evidence on bounded executor then return native async LLM token stream."""
        loop = asyncio.get_running_loop()
        citations, flat, prompt = await loop.run_in_executor(
            self._pool, self.prepare_complex_synthesis, query
        )
        if prompt is None:
            msg = self._insufficient

            async def _single() -> AsyncIterator[str]:
                yield msg

            return (), (), _single()

        async_gen_fn = getattr(self._model, "generate_stream_async", None)
        if callable(async_gen_fn):
            return citations, flat, async_gen_fn(prompt)

        sync_iter = self._model.generate_stream(prompt)

        async def _bridge() -> AsyncIterator[str]:
            try:
                for tok in sync_iter:
                    yield tok
            finally:
                close_fn = getattr(sync_iter, "close", None)
                if callable(close_fn):
                    close_fn()

        return citations, flat, _bridge()

    def _build_graph(self) -> Any:
        graph: Any = StateGraph(_GraphState)
        graph.add_node("decompose", self._node_decompose)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("grade", self._node_grade)
        graph.add_node("rewrite", self._node_rewrite)
        graph.add_node("synthesize", self._node_synthesize)
        graph.set_entry_point("decompose")
        graph.add_edge("decompose", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {"rewrite": "rewrite", "synthesize": "synthesize"},
        )
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("synthesize", END)
        return graph.compile()

    def _node_decompose(self, state: _GraphState) -> _GraphState:
        if self._det_decompose:
            fast_clauses = AgentWorkflowRules.split_compound_query(
                state["query"], limit=self._max_sub
            )
            if fast_clauses is not None:
                return {**state, "sub_questions": fast_clauses}
        prompt = f"{self._prompts['decomposer']}\n\nCâu hỏi gốc: {state['query']}"
        try:
            sub_q = AgentWorkflowRules.parse_sub_questions(
                self._model.generate(prompt), limit=self._max_sub
            )
        except ValidationError:
            sub_q = [state["query"]]
        return {**state, "sub_questions": sub_q}

    def _node_retrieve(self, state: _GraphState) -> _GraphState:
        retrieved = dict(state["retrieved_chunks"])
        missing = [sq for sq in state["sub_questions"] if sq not in retrieved]
        if not missing:
            return state
        if len(missing) == 1:
            res = self._retriever.retrieve(missing[0], top_k=self._top_k)
            retrieved[missing[0]] = list(res.results)
            return {**state, "retrieved_chunks": retrieved}

        def fetch_one(question: str) -> tuple[str, list[RetrievedChunk]]:
            outcome = self._retriever.retrieve(question, top_k=self._top_k)
            return question, list(outcome.results)

        for sq, chunks in self._pool.map(fetch_one, missing):
            retrieved[sq] = chunks
        return {**state, "retrieved_chunks": retrieved}

    def _node_grade(self, state: _GraphState) -> _GraphState:
        active = AgentWorkflowRules.active_retrievals(
            state["sub_questions"], state["retrieved_chunks"]
        )
        relevant: dict[str, list[RetrievedChunk]] = {}
        needs_rewrite: list[str] = []
        non_empty = [(sq, chunks) for sq, chunks in active.items() if chunks]
        for sq, chunks in active.items():
            if not chunks:
                relevant[sq] = []
                needs_rewrite.append(sq)

        if self._score_threshold is not None:
            for sq, chunks in non_empty:
                kept = AgentWorkflowRules.filter_by_score_threshold(chunks, self._score_threshold)
                relevant[sq] = kept
                if not kept:
                    needs_rewrite.append(sq)
            return {**state, "relevant_chunks": relevant, "needs_rewrite": needs_rewrite}

        if len(non_empty) > 1 and "batch_grader" in self._prompts:
            decisions_map = self._grade_in_single_batch(non_empty)
            for idx, (sq, chunks) in enumerate(non_empty):
                flags = decisions_map.get(idx, [True for _ in chunks])
                kept = [c for c, keep in zip(chunks, flags, strict=True) if keep]
                relevant[sq] = kept
                if not kept:
                    needs_rewrite.append(sq)
            return {**state, "relevant_chunks": relevant, "needs_rewrite": needs_rewrite}

        for sq, chunks in non_empty:
            numbered = "\n".join(
                f"[{i}] {c.text or c.text_preview}" for i, c in enumerate(chunks, start=1)
            )
            prompt = f"{self._prompts['grader']}\n\nCâu hỏi: {sq}\n\nCác đoạn:\n{numbered}"
            try:
                flags = AgentWorkflowRules.parse_grades(
                    self._model.generate(prompt), expected_count=len(chunks)
                )
            except ValidationError:
                flags = [True for _ in chunks]
            kept = [c for c, keep in zip(chunks, flags, strict=True) if keep]
            relevant[sq] = kept
            if not kept:
                needs_rewrite.append(sq)
        return {**state, "relevant_chunks": relevant, "needs_rewrite": needs_rewrite}

    def _grade_in_single_batch(
        self, items: list[tuple[str, list[RetrievedChunk]]]
    ) -> dict[int, list[bool]]:
        blocks: list[str] = []
        expected_lengths: dict[int, int] = {}
        for idx, (sq, chunks) in enumerate(items):
            expected_lengths[idx] = len(chunks)
            snippets = "\n".join(
                f"  [{j}] {c.text or c.text_preview}" for j, c in enumerate(chunks, start=1)
            )
            blocks.append(f'Câu hỏi "{idx}": {sq}\n{snippets}')
        prompt = f"{self._prompts['batch_grader']}\n\n" + "\n\n".join(blocks)
        try:
            return AgentWorkflowRules.parse_batch_grades(
                self._model.generate(prompt), expected_lengths=expected_lengths
            )
        except ValidationError:
            return {idx: [True] * count for idx, count in expected_lengths.items()}

    def _route_after_grade(self, state: _GraphState) -> str:
        counts = state["rewrite_counts"]
        actionable = [sq for sq in state["needs_rewrite"] if counts.get(sq, 0) < self._max_rewrites]
        return "rewrite" if actionable else "synthesize"

    def _node_rewrite(self, state: _GraphState) -> _GraphState:
        sub_questions = list(state["sub_questions"])
        counts = dict(state["rewrite_counts"])
        actionable = [
            old_sq
            for old_sq in state["needs_rewrite"]
            if counts.get(old_sq, 0) < self._max_rewrites
        ]
        if len(actionable) > 1 and "batch_rewriter" in self._prompts:
            lines = [f'"{idx}": {sq}' for idx, sq in enumerate(actionable)]
            prompt = f"{self._prompts['batch_rewriter']}\n\n" + "\n".join(lines)
            try:
                rewritten_map = AgentWorkflowRules.parse_batch_rewrites(
                    self._model.generate(prompt), expected_indices=list(range(len(actionable)))
                )
            except ValidationError:
                rewritten_map = dict(enumerate(actionable))
            for idx, old_sq in enumerate(actionable):
                sub_questions, counts = AgentWorkflowRules.record_rewrite(
                    sub_questions, counts, old_sq, rewritten_map[idx]
                )
            return {
                **state,
                "sub_questions": sub_questions,
                "rewrite_counts": counts,
                "needs_rewrite": [],
            }
        for old_sq in actionable:
            prompt = f"{self._prompts['rewriter']}\n\nCâu hỏi cần viết lại: {old_sq}"
            rewritten = self._model.generate(prompt).strip() or old_sq
            sub_questions, counts = AgentWorkflowRules.record_rewrite(
                sub_questions, counts, old_sq, rewritten
            )
        return {
            **state,
            "sub_questions": sub_questions,
            "rewrite_counts": counts,
            "needs_rewrite": [],
        }

    def _node_synthesize(self, state: _GraphState) -> _GraphState:
        if not AgentWorkflowRules.has_evidence(state["relevant_chunks"]):
            return {**state, "answer": self._insufficient, "citations": ()}
        context, citations = LegalAnswerVerifier.build_budgeted_synthesis_context(
            state["relevant_chunks"],
            difficulty=QueryDifficulty.HARD,
            max_input_tokens=self._max_ctx_tokens,
        )
        prompt = LegalAnswerVerifier.build_prefix_cached_prompt(
            self._prompts["synthesizer"], context, state["query"]
        )
        answer_text = self._model.generate(prompt)
        return {**state, "answer": answer_text, "citations": citations}
