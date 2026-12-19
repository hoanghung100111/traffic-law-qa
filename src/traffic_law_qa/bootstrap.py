"""Single composition root wiring HTTP application containers across roles."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from fastapi import FastAPI

from traffic_law_qa.adapters.embedding.http_embedding_adapter import HttpEmbeddingAdapter
from traffic_law_qa.adapters.embedding.memoized_embedding_adapter import (
    MemoizedDenseEmbeddingAdapter,
)
from traffic_law_qa.adapters.http.app_factory import create_http_app
from traffic_law_qa.adapters.http.chat_router import build_chat_router
from traffic_law_qa.adapters.http.internal_routers import build_internal_router
from traffic_law_qa.adapters.http.middleware import inject_outbound_request_id
from traffic_law_qa.adapters.http.ops_router import build_ops_router
from traffic_law_qa.adapters.http.query_router import build_query_router
from traffic_law_qa.adapters.llm.http_downstream_adapters import (
    HttpChunkRetrievalAdapter,
    HttpLegalAgentAdapter,
)
from traffic_law_qa.adapters.llm.jev_classifier_adapter import JevClassifierAdapter
from traffic_law_qa.adapters.observability.langfuse_observer import LangfuseObserverAdapter
from traffic_law_qa.adapters.persistence.postgres_chat_repository import PostgresChatRepository
from traffic_law_qa.adapters.persistence.sqlite_chat_repository import SqliteChatRepository
from traffic_law_qa.adapters.security.google_service_auth import build_internal_http_auth
from traffic_law_qa.adapters.security.google_token_verifier import GoogleTokenVerifierAdapter
from traffic_law_qa.adapters.security.redis_rate_limiter import RedisSlidingWindowRateLimiter
from traffic_law_qa.adapters.security.sliding_window_rate_limiter import SlidingWindowRateLimiter
from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.application.manage_chat import ManageChatUseCase
from traffic_law_qa.config.settings import AppSettings
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.incident_diagnostician import SloPolicy
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.telemetry_aggregator import TelemetryAggregator
from traffic_law_qa.ports.chat_port import ChatRepositoryPort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort, TextGenerationPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort
from traffic_law_qa.ports.security_port import RateLimiterPort
from traffic_law_qa.rag_wiring import (
    build_agent_adapter,
    build_cache_stack,
    build_dense_embedder,
    build_query_analyzer,
    build_retriever_use_case,
    build_text_generator,
)

ServiceRole = Literal["unified", "gateway", "retriever", "embedder", "agent"]


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root structured logging once at process startup."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@dataclass
class ApplicationContainer:
    """Holds wired FastAPI application alongside lifecycle cleanup hooks."""

    http_app: FastAPI
    answer_use_case: AnswerQueryUseCase | None = None
    close_callbacks: tuple[Callable[[], None], ...] = ()


def _build_chat_repository(
    settings: AppSettings, closers: list[Callable[[], None]]
) -> ChatRepositoryPort:
    if settings.database.backend == "postgres":
        assert settings.database.database_url is not None
        pg_repo = PostgresChatRepository(
            dsn=settings.database.database_url,
            schema_path=settings.paths.sql_dir / "postgres_chat_schema.sql",
            timeout_seconds=settings.database.connect_timeout_seconds,
            pool_max_size=settings.database.pool_max_size,
        )
        closers.append(pg_repo.close)
        repo: ChatRepositoryPort = pg_repo
    else:
        repo = SqliteChatRepository(
            db_path=settings.database.sqlite_path,
            schema_path=settings.paths.sql_dir / "sqlite_chat_schema.sql",
            timeout_seconds=settings.database.connect_timeout_seconds,
        )
    repo.initialize()
    return repo


def build_production_container(
    settings: AppSettings,
    role: ServiceRole = "unified",
) -> ApplicationContainer:
    """Wire production adapters according to selected deployment role."""
    from qdrant_client import QdrantClient

    closers: list[Callable[[], None]] = []
    exact_cache, semantic_cache, redis_client = build_cache_stack(settings, closers)
    analyzer = build_query_analyzer(settings)
    local_limiter = SlidingWindowRateLimiter(enabled=settings.security.rate_limit_enabled)
    limiter: RateLimiterPort = (
        RedisSlidingWindowRateLimiter(
            redis_client=redis_client,
            fallback=local_limiter,
            enabled=settings.security.rate_limit_enabled,
        )
        if redis_client is not None
        else local_limiter
    )
    verifier = GoogleTokenVerifierAdapter(
        client_id=settings.security.google_client_id,
        timeout_seconds=settings.security.google_auth_timeout_seconds,
    )
    medium_synth: TextGenerationPort | None = None
    retriever_uc_ref: Any = None

    if role == "gateway" or settings.server.deployment_mode == "distributed":
        targets = [
            settings.services.embedder_url,
            settings.services.retriever_url,
            settings.services.agent_url,
        ]
        auth = build_internal_http_auth(settings.security.internal_auth_mode, targets)
        client = httpx.Client(auth=auth, event_hooks={"request": [inject_outbound_request_id]})
        closers.append(client.close)
        dense_port: DenseEmbeddingPort = MemoizedDenseEmbeddingAdapter(
            HttpEmbeddingAdapter(
                client=client,
                base_url=settings.services.embedder_url,
                timeout_seconds=settings.services.embedder_timeout_seconds,
                dimension=settings.embedding.dimension,
            )
        )
        retriever_port: ChunkRetrievalPort = HttpChunkRetrievalAdapter(
            client=client,
            base_url=settings.services.retriever_url,
            timeout_seconds=settings.services.retriever_timeout_seconds,
        )
        agent_port: LegalAgentPort = HttpLegalAgentAdapter(
            client=client,
            base_url=settings.services.agent_url,
            timeout_seconds=settings.services.agent_timeout_seconds,
        )
        internal_routers = []
    else:
        qdrant = QdrantClient(
            url=settings.retriever.qdrant_url,
            api_key=settings.retriever.qdrant_api_key,
        )
        closers.append(qdrant.close)
        dense_port = build_dense_embedder(settings)
        retriever_uc = build_retriever_use_case(settings, dense_port, qdrant, analyzer)
        retriever_uc_ref = retriever_uc
        retriever_port = retriever_uc
        hard_synth = build_text_generator(settings)
        med_override = settings.inference.generation.medium_model
        medium_synth = (
            build_text_generator(settings, model_override=med_override)
            if med_override
            else hard_synth
        )
        agent_instance = build_agent_adapter(settings, retriever_uc, text_model=hard_synth)
        closers.append(agent_instance.close)
        agent_port = agent_instance
        should_mount_internal = (
            role in ("embedder", "retriever", "agent") or settings.server.expose_internal_in_unified
        )
        internal_routers = (
            [
                build_internal_router(
                    embedder=dense_port,
                    retriever=retriever_uc,
                    agent=agent_port,
                    shared_token=settings.security.internal_shared_token,
                )
            ]
            if should_mount_internal
            else []
        )

    cls_examples = [t for items in settings.classifier.prototypes.values() for t in items]
    classifier = QueryClassifier(
        similarity_threshold=settings.classifier.similarity_threshold,
        prototypes=settings.classifier.prototypes,
        prototype_embeddings=dense_port.embed_documents(cls_examples),
        keywords=settings.classifier.keywords,
        conformal_quantile=settings.classifier.conformal_quantile,
    )
    jev_classifier = None
    if settings.classifier.jev_api_key:
        jev_client = httpx.Client()
        closers.append(jev_client.close)
        jev_classifier = JevClassifierAdapter(
            client=jev_client,
            api_key=settings.classifier.jev_api_key,
            model=settings.classifier.jev_model,
            timeout=settings.classifier.jev_timeout_seconds,
            min_confidence=settings.classifier.jev_min_confidence,
        )
    slo_cfg = settings.ops.slo
    slo_policy = SloPolicy(**slo_cfg.model_dump())
    telemetry = TelemetryAggregator(
        long_window_seconds=slo_cfg.long_window_seconds,
        short_window_seconds=slo_cfg.short_window_seconds,
        latency_threshold_ms=slo_cfg.latency_threshold_ms,
    )
    answer_uc = AnswerQueryUseCase(
        cache=exact_cache,
        classifier=classifier,
        dense_embedder=dense_port,
        retriever=retriever_port,
        legal_agent=agent_port,
        formatter=LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer),
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        max_query_length=settings.server.max_query_length,
        query_analyzer=analyzer,
        telemetry=telemetry,
        jev_classifier=jev_classifier,
        semantic_cache=semantic_cache,
        medium_synthesizer=medium_synth,
        synthesizer_prompt=settings.prompts.get("synthesizer", ""),
        jev_escalation_only=settings.classifier.jev_escalation_only,
        singleflight_enabled=settings.cache.singleflight_enabled,
        max_context_tokens=settings.inference.generation.max_context_tokens,
    )
    closers.append(answer_uc.close)
    chat_uc = ManageChatUseCase(
        repository=_build_chat_repository(settings, closers),
        answer_use_case=answer_uc,
        default_title=settings.responses.default_session_title,
    )

    def check_readiness() -> dict[str, Any]:
        corpus_ok = not settings.retriever.graph_expansion.enabled or (
            settings.paths.law_chunks_path.is_file() and settings.paths.decree_chunks_path.is_file()
        )
        qdrant_ok = True
        if retriever_uc_ref is not None:
            try:
                pts = retriever_uc_ref.count_indexed_points()
                qdrant_ok = pts is None or pts >= 0
            except Exception:  # noqa: BLE001
                qdrant_ok = False
        return {
            "ready": corpus_ok and qdrant_ok,
            "corpus_loaded": corpus_ok,
            "qdrant_ok": qdrant_ok,
        }

    is_production = settings.server.app_env == "production"
    langfuse_observer = LangfuseObserverAdapter(
        public_key=settings.observability.langfuse_public_key,
        secret_key=settings.observability.langfuse_secret_key,
        host=settings.observability.langfuse_host,
    )
    closers.append(langfuse_observer.flush)
    routers = [
        build_query_router(
            query_use_case=answer_uc,
            rate_limiter=limiter,
            query_limit_per_window=settings.security.query_rate_limit_per_minute,
            rate_window_seconds=settings.security.rate_limit_window_seconds,
            web_dir=settings.paths.web_dir,
            readiness_check=check_readiness,
            telemetry=telemetry,
            trusted_proxy_hops=settings.security.trusted_proxy_hops,
            heartbeat_seconds=settings.server.sse_heartbeat_seconds,
            trace_observer=langfuse_observer,
        ),
        build_chat_router(
            chat_use_case=chat_uc,
            token_verifier=verifier,
            rate_limiter=limiter,
            chat_limit_per_window=settings.security.chat_rate_limit_per_minute,
            rate_window_seconds=settings.security.rate_limit_window_seconds,
        ),
        build_ops_router(
            telemetry=telemetry,
            slo_policy=slo_policy,
            ops_auth_token=settings.security.ops_auth_token,
            require_auth=is_production,
        ),
        *internal_routers,
    ]

    def shutdown_all() -> None:
        for fn in closers:
            fn()

    app = create_http_app(
        title="Traffic Law QA Service",
        routers=routers,
        cors_origins=settings.server.cors_origins,
        max_body_bytes=settings.server.request_body_limit_bytes,
        web_dir=settings.paths.web_dir,
        on_shutdown=shutdown_all,
        telemetry=telemetry,
        max_concurrent_requests=settings.server.max_concurrent_requests,
        admission_timeout_seconds=settings.server.admission_timeout_seconds,
        enable_docs=not is_production,
    )
    return ApplicationContainer(
        http_app=app,
        answer_use_case=answer_uc,
        close_callbacks=tuple(closers),
    )
