"""Unit tests for application use cases using in-memory fake port adapters."""

from collections.abc import Sequence

import pytest

from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.application.index_corpus import IndexCorpusUseCase
from traffic_law_qa.application.manage_chat import ManageChatUseCase
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase
from traffic_law_qa.application.run_legal_agent import RunLegalAgentUseCase
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import (
    Answer,
    ChatMessage,
    ChatSession,
    CorpusChunk,
    IndexRecord,
    NewChatMessage,
    RetrievedChunk,
)
from traffic_law_qa.domain.exceptions import (
    DependencyUnavailableError,
    NotFoundError,
    ValidationError,
)
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.value_objects import LegalSource, Page, QueryClass, SparseQuery


class FakeCache:
    def __init__(self) -> None:
        self.store: dict[str, Answer] = {}

    def get(self, query: str) -> Answer | None:
        return self.store.get(query)

    def put(self, query: str, answer: Answer) -> None:
        self.store[query] = answer


class FakeDenseEmbedder:
    @property
    def dimension(self) -> int:
        return 2

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [(1.0, 0.0) for _ in texts]

    def embed_query(self, query: str) -> tuple[float, ...]:
        return (1.0, 0.0)


class FakeSparseEmbedder:
    def embed_documents(self, texts: Sequence[str]) -> list[SparseQuery]:
        return [SparseQuery(indices=(1, 3), values=(0.8, 0.4)) for _ in texts]

    def embed_query(self, query: str) -> SparseQuery:
        return SparseQuery(indices=(1, 3), values=(0.8, 0.4))


class FakeHybridSearch:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[LegalSource, int]] = []

    def search(
        self,
        dense: Sequence[float],
        sparse: SparseQuery,
        source: LegalSource,
        top_k: int,
    ) -> list[RetrievedChunk]:
        self.calls.append((source, top_k))
        if source == LegalSource.NGHI_DINH and len(self._chunks) == 1:
            return []
        return self._chunks[:top_k]

    def count_points(self) -> int | None:
        return len(self._chunks)


class FakeReranker:
    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        return list(reversed(chunks))


class FakeTextModel:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def generate(self, prompt: str) -> str:
        return self._responses.pop(0)


class FailingAgent:
    def answer_complex_query(self, query: str) -> Answer:
        raise DependencyUnavailableError("LLM upstream down")


class FakeIndexWriter:
    def __init__(self) -> None:
        self.created_dim: int | None = None
        self.written: list[IndexRecord] = []

    def create_fresh_collection(self, dimension: int) -> None:
        self.created_dim = dimension

    def write_batch(self, records: Sequence[IndexRecord]) -> None:
        self.written.extend(records)


class FakeChatRepo:
    def __init__(self) -> None:
        self.sessions: dict[str, ChatSession] = {}
        self.messages: dict[str, list[ChatMessage]] = {}

    def initialize(self) -> None:
        return None

    def create_session(self, user_id: str, title: str) -> ChatSession:
        sid = "a" * 32
        session = ChatSession(
            id=sid,
            user_id=user_id,
            title=title,
            created_at="2026-11-30T00:00:00+00:00",
            updated_at="2026-11-30T00:00:00+00:00",
        )
        self.sessions[sid] = session
        self.messages[sid] = []
        return session

    def list_sessions(self, user_id: str) -> list[ChatSession]:
        return [s for s in self.sessions.values() if s.user_id == user_id]

    def page_sessions(
        self, user_id: str, limit: int, cursor: str | None = None
    ) -> Page[ChatSession]:
        return Page(items=tuple(self.list_sessions(user_id)[:limit]), next_cursor=None)

    def rename_session(self, user_id: str, session_id: str, title: str) -> bool:
        session = self.sessions.get(session_id)
        if session is None or session.user_id != user_id:
            return False
        self.sessions[session_id] = ChatSession(
            id=session.id,
            user_id=session.user_id,
            title=title,
            created_at=session.created_at,
            updated_at=session.updated_at,
        )
        return True

    def delete_session(self, user_id: str, session_id: str) -> bool:
        session = self.sessions.get(session_id)
        if session is None or session.user_id != user_id:
            return False
        del self.sessions[session_id]
        return True

    def owns_session(self, user_id: str, session_id: str) -> bool:
        session = self.sessions.get(session_id)
        return session is not None and session.user_id == user_id

    def list_messages(self, user_id: str, session_id: str) -> list[ChatMessage] | None:
        if not self.owns_session(user_id, session_id):
            return None
        return list(self.messages[session_id])

    def page_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int,
        cursor: str | None = None,
    ) -> Page[ChatMessage] | None:
        msgs = self.list_messages(user_id, session_id)
        if msgs is None:
            return None
        return Page(items=tuple(msgs[:limit]), next_cursor=None)

    def append_exchange(
        self,
        user_id: str,
        session_id: str,
        messages: Sequence[NewChatMessage],
    ) -> bool:
        if not self.owns_session(user_id, session_id):
            return False
        for idx, msg in enumerate(messages, start=1):
            self.messages[session_id].append(
                ChatMessage(
                    id=f"{idx:032x}",
                    session_id=session_id,
                    user_id=user_id,
                    role=msg.role,
                    content=msg.content,
                    citations=msg.citations,
                    created_at="2026-11-30T00:00:01+00:00",
                    sequence=idx,
                )
            )
        return True


def _sample_chunk(chunk_id: str = "nd168_d7_k3") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=0.9,
        loai_van_ban="nghi_dinh",
        so_hieu="168/2024/NĐ-CP",
        dieu_so=7,
        khoan_so=3,
        muc_phat_tu=800000,
        muc_phat_den=1000000,
        text="Vượt đèn đỏ xe mô tô.",
    )


def test_retrieve_chunks_fallback_to_all_and_rerank() -> None:
    router = SourceRouter(
        prototypes={"nghi_dinh": ("phạt",), "luat": ("quy định",)},
        prototype_embeddings=[(1.0, 0.0), (0.0, 1.0)],
        gap=0.05,
    )
    search = FakeHybridSearch([_sample_chunk("c1")])
    use_case = RetrieveChunksUseCase(
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        source_router=router,
        hybrid_search=search,
        reranker=FakeReranker(),
    )

    result = use_case.retrieve("xe máy vượt đèn đỏ", top_k=3)
    assert result.source == LegalSource.ALL
    assert len(result.results) == 1
    assert search.calls[0][0] == LegalSource.NGHI_DINH
    assert search.calls[1][0] == LegalSource.ALL


def test_run_legal_agent_rewrites_and_synthesizes_grounded_answer() -> None:
    router = SourceRouter(
        prototypes={"nghi_dinh": ("phạt",), "luat": ("quy định",)},
        prototype_embeddings=[(1.0, 0.0), (0.0, 1.0)],
        gap=0.05,
    )
    retriever = RetrieveChunksUseCase(
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        source_router=router,
        hybrid_search=FakeHybridSearch([_sample_chunk("c1"), _sample_chunk("c2")]),
    )
    llm = FakeTextModel(
        [
            '{"sub_questions": ["mức phạt vượt đèn đỏ"]}',
            "[false, false]",
            "mức xử phạt xe mô tô không chấp hành đèn tín hiệu",
            "[true, false]",
            "Theo Điều 7 Khoản 3 Nghị định 168/2024/NĐ-CP phạt từ 800.000 đến 1.000.000 đồng.",
        ]
    )
    agent = RunLegalAgentUseCase(
        text_model=llm,
        retriever=retriever,
        prompts={
            "decomposer": "Decompose",
            "grader": "Grade",
            "rewriter": "Rewrite",
            "synthesizer": "Synthesize",
        },
        insufficient_evidence_answer="Thiếu căn cứ.",
        max_sub_questions=4,
        max_rewrites=2,
        top_k_per_question=2,
    )

    answer = agent.answer_complex_query("vừa vượt đèn đỏ vừa không gương")
    assert answer.query_class == QueryClass.COMPLEX_LEGAL
    assert answer.citations == ("Điều 7 Khoản 3 — 168/2024/NĐ-CP",)
    assert "800.000" in answer.answer


def test_answer_query_caches_hits_and_falls_back_when_agent_down() -> None:
    classifier = QueryClassifier(
        similarity_threshold=0.5,
        prototypes={
            "out_of_scope": ("thời tiết",),
            "simple_legal": ("phạt",),
            "complex_legal": ("tổng cộng",),
        },
        prototype_embeddings=[(0.0, 1.0), (1.0, 0.0), (0.7, 0.7)],
        keywords={
            "out_of_scope": ("thời tiết",),
            "complex_legal": ("tổng cộng",),
            "simple_legal": ("phạt bao nhiêu",),
        },
    )
    router = SourceRouter(
        prototypes={"nghi_dinh": ("phạt",), "luat": ("luật",)},
        prototype_embeddings=[(1.0, 0.0), (0.0, 1.0)],
        gap=0.05,
    )
    retriever = RetrieveChunksUseCase(
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        source_router=router,
        hybrid_search=FakeHybridSearch([_sample_chunk("c1"), _sample_chunk("c2")]),
    )
    cache = FakeCache()
    use_case = AnswerQueryUseCase(
        cache=cache,
        classifier=classifier,
        dense_embedder=FakeDenseEmbedder(),
        retriever=retriever,
        legal_agent=FailingAgent(),
        formatter=LegalAnswerFormatter(no_chunks_message="Không có thông tin."),
        out_of_scope_answer="Ngoài phạm vi.",
    )

    first = use_case.execute("vượt đèn đỏ phạt bao nhiêu")
    assert first.cache_hit is False
    assert first.timings.total_ms >= 0.0

    second = use_case.execute("vượt đèn đỏ phạt bao nhiêu")
    assert second.cache_hit is True

    fallback = use_case.execute("vừa say rượu vừa vượt đèn đỏ phạt tổng cộng sao")
    assert fallback.query_class == QueryClass.COMPLEX_LEGAL
    assert len(fallback.citations) == 1


def test_manage_chat_enforces_tenant_isolation_against_idor() -> None:
    classifier = QueryClassifier(
        similarity_threshold=0.5,
        prototypes={
            "out_of_scope": ("thời tiết",),
            "simple_legal": ("phạt",),
            "complex_legal": ("tổng cộng",),
        },
        prototype_embeddings=[(0.0, 1.0), (1.0, 0.0), (0.7, 0.7)],
        keywords={
            "out_of_scope": ("thời tiết",),
            "complex_legal": ("tổng cộng",),
            "simple_legal": ("phạt bao nhiêu",),
        },
    )
    router = SourceRouter(
        prototypes={"nghi_dinh": ("phạt",), "luat": ("luật",)},
        prototype_embeddings=[(1.0, 0.0), (0.0, 1.0)],
        gap=0.05,
    )
    retriever = RetrieveChunksUseCase(
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        source_router=router,
        hybrid_search=FakeHybridSearch([_sample_chunk("c1"), _sample_chunk("c2")]),
    )
    answer_uc = AnswerQueryUseCase(
        cache=FakeCache(),
        classifier=classifier,
        dense_embedder=FakeDenseEmbedder(),
        retriever=retriever,
        legal_agent=FailingAgent(),
        formatter=LegalAnswerFormatter(no_chunks_message="Không có thông tin."),
        out_of_scope_answer="Ngoài phạm vi.",
    )
    chat_uc = ManageChatUseCase(
        repository=FakeChatRepo(),
        answer_use_case=answer_uc,
        default_title="Cuộc trò chuyện mới",
    )

    alice_session = chat_uc.create_session("google:alice", "Hỏi luật")
    with pytest.raises(NotFoundError):
        chat_uc.list_messages("google:bob", alice_session.id)
    with pytest.raises(NotFoundError):
        chat_uc.send_message("google:bob", alice_session.id, "vượt đèn đỏ phạt bao nhiêu")

    reply = chat_uc.send_message("google:alice", alice_session.id, "vượt đèn đỏ phạt bao nhiêu")
    assert reply.query_class == QueryClass.SIMPLE_LEGAL
    assert len(chat_uc.list_messages("google:alice", alice_session.id)) == 2


def test_index_corpus_validates_vectors_and_writes_batches() -> None:
    writer = FakeIndexWriter()
    use_case = IndexCorpusUseCase(
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        index_writer=writer,
        batch_size=2,
    )
    chunks = [
        CorpusChunk(chunk_id="c1", point_id=101, text="Điều 1", payload={"chunk_id": "c1"}),
        CorpusChunk(chunk_id="c2", point_id=102, text="Điều 2", payload={"chunk_id": "c2"}),
    ]
    count = use_case.index(chunks)
    assert count == 2
    assert writer.created_dim == 2
    assert len(writer.written) == 2

    with pytest.raises(ValidationError):
        use_case.index([])


def test_evaluate_system_use_case_latency_and_cases() -> None:
    from traffic_law_qa.application.evaluate_system import EvaluateSystemUseCase
    from traffic_law_qa.domain.value_objects import EvalCaseSpec

    summary = EvaluateSystemUseCase.measure_latency(
        probe=lambda q: (True, {"retrieve_ms": 2.0, "total_ms": 3.0}),
        queries=["câu 1", "câu 2"],
        count=4,
        concurrency=2,
    )
    assert summary.successes == 4
    assert summary.stage_averages_ms["retrieve_ms"] == 2.0

    report = EvaluateSystemUseCase.evaluate_cases(
        cases=[EvalCaseSpec(case_id="tc_1", query="thời tiết", expected_path="out_of_scope")],
        dataset_sha256="c" * 64,
        ask=lambda q: {"query_class": "out_of_scope", "answer": "Ngoài phạm vi", "citations": []},
    )
    assert report["avg_score"] == 1.0
    assert report["passed"] == 1
