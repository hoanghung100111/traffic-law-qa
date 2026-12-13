"""Deterministic in-memory hexagonal container used by integration or benchmark tests."""

from collections.abc import Iterator, Sequence

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter
from traffic_law_qa.adapters.http.app_factory import create_http_app
from traffic_law_qa.adapters.http.chat_router import build_chat_router
from traffic_law_qa.adapters.http.internal_routers import build_internal_router
from traffic_law_qa.adapters.http.ops_router import build_ops_router
from traffic_law_qa.adapters.http.query_router import build_query_router
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.persistence.sqlite_chat_repository import SqliteChatRepository
from traffic_law_qa.adapters.security.sliding_window_rate_limiter import SlidingWindowRateLimiter
from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.application.manage_chat import ManageChatUseCase
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase
from traffic_law_qa.bootstrap import ApplicationContainer
from traffic_law_qa.config.settings import AppSettings
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.domain.exceptions import AuthenticationError
from traffic_law_qa.domain.incident_diagnostician import SloPolicy
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.telemetry_aggregator import TelemetryAggregator
from traffic_law_qa.domain.value_objects import LegalSource, SparseQuery


class DeterministicTestEmbedder:
    @property
    def dimension(self) -> int:
        return 3

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> tuple[float, ...]:
        lowered = query.lower()
        if any(w in lowered for w in ("thời tiết", "xăng", "phở", "bóng đá")):
            return (1.0, 0.0, 0.0)
        if any(w in lowered for w in ("tổng cộng", "vừa", "so sánh", "hình sự")):
            return (0.0, 0.0, 1.0)
        return (0.0, 1.0, 0.0)


class DeterministicSparseEmbedder:
    def embed_documents(self, texts: Sequence[str]) -> list[SparseQuery]:
        return [SparseQuery(indices=(1, 2), values=(0.9, 0.5)) for _ in texts]

    def embed_query(self, query: str) -> SparseQuery:
        return SparseQuery(indices=(1, 2), values=(0.9, 0.5))


class InMemoryHybridSearch:
    def __init__(self, chunks: Sequence[RetrievedChunk]) -> None:
        self._chunks = tuple(chunks)

    def search(
        self,
        dense: Sequence[float],
        sparse: SparseQuery,
        source: LegalSource,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if source == LegalSource.ALL:
            return list(self._chunks[:top_k])
        filtered = [c for c in self._chunks if c.loai_van_ban == str(source)]
        return (filtered or list(self._chunks))[:top_k]

    def count_points(self) -> int | None:
        return len(self._chunks)


class DeterministicTokenVerifier:
    def verify_bearer_token(self, token: str) -> str:
        if not token.startswith("test-token:") or len(token) <= len("test-token:"):
            raise AuthenticationError("Invalid test bearer token")
        subject = token.split(":", 1)[1].strip()
        return f"google:{subject}"


class DeterministicTextModel:
    def generate(self, prompt: str) -> str:
        if "sub_questions" in prompt:
            return '{"sub_questions": ["mức phạt vi phạm giao thông"]}'
        if "[true" in prompt or "JSON array" in prompt:
            return "[true]"
        return "Tổng hợp căn cứ pháp lý từ các điều khoản truy xuất được."

    def generate_stream(self, prompt: str) -> Iterator[str]:
        text = self.generate(prompt)
        words = text.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx + 1 < len(words) else ""
            yield f"{word}{suffix}"


def build_test_container(
    settings: AppSettings,
    chunks: Sequence[RetrievedChunk],
    query_rate_limit_override: int | None = None,
) -> ApplicationContainer:
    """Assemble full hexagonal stack backed by deterministic in-memory AI/vector ports."""
    dense = DeterministicTestEmbedder()
    sparse = DeterministicSparseEmbedder()
    cls_examples = [t for items in settings.classifier.prototypes.values() for t in items]
    classifier = QueryClassifier(
        similarity_threshold=settings.classifier.similarity_threshold,
        prototypes=settings.classifier.prototypes,
        prototype_embeddings=dense.embed_documents(cls_examples),
        keywords=settings.classifier.keywords,
    )
    proto_texts = [t for items in settings.retriever.source_prototypes.values() for t in items]
    router = SourceRouter(
        prototypes=settings.retriever.source_prototypes,
        prototype_embeddings=dense.embed_documents(proto_texts),
        gap=settings.retriever.source_gap,
    )
    retriever_uc = RetrieveChunksUseCase(
        dense_embedder=dense,
        sparse_embedder=sparse,
        source_router=router,
        hybrid_search=InMemoryHybridSearch(chunks),
    )
    agent = LangGraphAgentAdapter(
        text_model=DeterministicTextModel(),
        retriever=retriever_uc,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        max_sub_questions=settings.inference.agent.max_sub_questions,
        max_rewrites=settings.inference.agent.max_rewrites,
        top_k_per_question=1,
    )
    cache = MemoryCacheAdapter(
        version=settings.cache.version,
        ttl_seconds=settings.cache.ttl_seconds,
        enabled=settings.cache.backend != "disabled",
    )
    formatter = LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer)
    slo_cfg = settings.ops.slo
    slo_policy = SloPolicy(**slo_cfg.model_dump())
    telemetry = TelemetryAggregator(
        long_window_seconds=slo_cfg.long_window_seconds,
        short_window_seconds=slo_cfg.short_window_seconds,
        latency_threshold_ms=slo_cfg.latency_threshold_ms,
    )
    answer_uc = AnswerQueryUseCase(
        cache=cache,
        classifier=classifier,
        dense_embedder=dense,
        retriever=retriever_uc,
        legal_agent=agent,
        formatter=formatter,
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        max_query_length=settings.server.max_query_length,
        telemetry=telemetry,
    )
    chat_repo = SqliteChatRepository(
        db_path=settings.database.sqlite_path,
        schema_path=settings.paths.sql_dir / "sqlite_chat_schema.sql",
        timeout_seconds=settings.database.connect_timeout_seconds,
    )
    chat_repo.initialize()
    chat_uc = ManageChatUseCase(
        repository=chat_repo,
        answer_use_case=answer_uc,
        default_title=settings.responses.default_session_title,
    )
    limiter = SlidingWindowRateLimiter(enabled=settings.security.rate_limit_enabled)
    verifier = DeterministicTokenVerifier()
    q_limit = query_rate_limit_override or settings.security.query_rate_limit_per_minute

    routers = [
        build_query_router(
            query_use_case=answer_uc,
            rate_limiter=limiter,
            query_limit_per_window=q_limit,
            rate_window_seconds=settings.security.rate_limit_window_seconds,
            web_dir=settings.paths.web_dir,
        ),
        build_chat_router(
            chat_use_case=chat_uc,
            token_verifier=verifier,
            rate_limiter=limiter,
            chat_limit_per_window=settings.security.chat_rate_limit_per_minute,
            rate_window_seconds=settings.security.rate_limit_window_seconds,
        ),
        build_ops_router(telemetry=telemetry, slo_policy=slo_policy),
        build_internal_router(embedder=dense, retriever=retriever_uc, agent=agent),
    ]
    app = create_http_app(
        title="Traffic Law QA Test Service",
        routers=routers,
        cors_origins=settings.server.cors_origins,
        max_body_bytes=settings.server.request_body_limit_bytes,
        web_dir=settings.paths.web_dir,
        telemetry=telemetry,
    )
    return ApplicationContainer(http_app=app, answer_use_case=answer_uc)
