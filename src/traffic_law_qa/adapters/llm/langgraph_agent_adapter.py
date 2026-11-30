"""LangGraph state-machine adapter implementing the LegalAgentPort contract."""

from collections.abc import Mapping
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from traffic_law_qa.domain.agent_workflow import AgentWorkflowRules
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import Answer, RetrievedChunk
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.domain.value_objects import QueryClass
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


class LangGraphAgentAdapter:
    """Executes bounded LangGraph legal reasoning workflow via injected ports."""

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
        self._insufficient = insufficient_evidence_answer
        self._max_sub = max_sub_questions
        self._max_rewrites = max_rewrites
        self._top_k = top_k_per_question
        self._compiled: Any = self._build_graph()

    def answer_complex_query(self, query: str) -> Answer:
        """Invoke compiled LangGraph state machine returning a grounded Answer."""
        cleaned = query.strip()
        if not cleaned:
            raise ValidationError("Query cannot be empty")
        initial: _GraphState = {
            "query": cleaned,
            "sub_questions": [],
            "retrieved_chunks": {},
            "relevant_chunks": {},
            "needs_rewrite": [],
            "rewrite_counts": {},
            "answer": "",
            "citations": (),
        }
        final: _GraphState = self._compiled.invoke(initial)
        return Answer(
            query=cleaned,
            answer=final["answer"],
            query_class=QueryClass.COMPLEX_LEGAL,
            citations=tuple(final["citations"]),
        )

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
        prompt = f"{self._prompts['decomposer']}\n\nCâu hỏi gốc: {state['query']}"
        try:
            sub_q = AgentWorkflowRules.parse_sub_questions(
                self._model.generate(prompt),
                limit=self._max_sub,
            )
        except ValidationError:
            sub_q = [state["query"]]
        return {**state, "sub_questions": sub_q}

    def _node_retrieve(self, state: _GraphState) -> _GraphState:
        retrieved = dict(state["retrieved_chunks"])
        for sq in state["sub_questions"]:
            if sq not in retrieved:
                res = self._retriever.retrieve(sq, top_k=self._top_k)
                retrieved[sq] = list(res.results)
        return {**state, "retrieved_chunks": retrieved}

    def _node_grade(self, state: _GraphState) -> _GraphState:
        active = AgentWorkflowRules.active_retrievals(
            state["sub_questions"],
            state["retrieved_chunks"],
        )
        relevant: dict[str, list[RetrievedChunk]] = {}
        needs_rewrite: list[str] = []
        for sq, chunks in active.items():
            if not chunks:
                relevant[sq] = []
                needs_rewrite.append(sq)
                continue
            numbered = "\n".join(
                f"[{i}] {c.text or c.text_preview}" for i, c in enumerate(chunks, start=1)
            )
            prompt = f"{self._prompts['grader']}\n\nCâu hỏi: {sq}\n\nCác đoạn:\n{numbered}"
            try:
                decisions = AgentWorkflowRules.parse_grades(
                    self._model.generate(prompt),
                    expected_count=len(chunks),
                )
            except ValidationError:
                decisions = [True for _ in chunks]
            kept = [c for c, keep in zip(chunks, decisions, strict=True) if keep]
            relevant[sq] = kept
            if not kept:
                needs_rewrite.append(sq)
        return {**state, "relevant_chunks": relevant, "needs_rewrite": needs_rewrite}

    def _route_after_grade(self, state: _GraphState) -> str:
        counts = state["rewrite_counts"]
        actionable = [sq for sq in state["needs_rewrite"] if counts.get(sq, 0) < self._max_rewrites]
        return "rewrite" if actionable else "synthesize"

    def _node_rewrite(self, state: _GraphState) -> _GraphState:
        sub_questions = list(state["sub_questions"])
        counts = dict(state["rewrite_counts"])
        for old_sq in state["needs_rewrite"]:
            if counts.get(old_sq, 0) >= self._max_rewrites:
                continue
            prompt = f"{self._prompts['rewriter']}\n\nCâu hỏi cần viết lại: {old_sq}"
            rewritten = self._model.generate(prompt).strip() or old_sq
            sub_questions, counts = AgentWorkflowRules.record_rewrite(
                sub_questions,
                counts,
                old_sq,
                rewritten,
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
        context, citations = LegalAnswerFormatter.build_synthesis_context(state["relevant_chunks"])
        prompt = (
            f"{self._prompts['synthesizer']}\n\n"
            f"Câu hỏi: {state['query']}\n\n"
            f"Văn bản pháp luật:\n{context}\n\n"
            "Trả lời:"
        )
        answer_text = self._model.generate(prompt)
        return {**state, "answer": answer_text, "citations": citations}
