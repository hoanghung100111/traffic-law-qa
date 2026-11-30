"""Single composition root wiring ports, domain services, use cases, adapters."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import httpx
import redis
from fastapi import FastAPI

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter
from traffic_law_qa.adapters.cache.redis_cache_adapter import RedisCacheAdapter
from traffic_law_qa.adapters.embedding.fastembed_sparse_adapter import FastEmbedSparseAdapter
from traffic_law_qa.adapters.embedding.http_embedding_adapter import HttpEmbeddingAdapter
from traffic_law_qa.adapters.embedding.litellm_embedding_adapter import LiteLLMEmbeddingAdapter
from traffic_law_qa.adapters.embedding.torch_embedding_adapter import TorchEmbeddingAdapter
from traffic_law_qa.adapters.http.app_factory import create_http_app
from traffic_law_qa.adapters.http.chat_router import build_chat_router
from traffic_law_qa.adapters.http.internal_routers import build_internal_router
from traffic_law_qa.adapters.http.middleware import inject_outbound_request_id
from traffic_law_qa.adapters.http.query_router import build_query_router
from traffic_law_qa.adapters.llm.http_downstream_adapters import (
    HttpChunkRetrievalAdapter,
    HttpLegalAgentAdapter,
)
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.llm.litellm_generation_adapter import LiteLLMGenerationAdapter
from traffic_law_qa.adapters.persistence.postgres_chat_repository import PostgresChatRepository
from traffic_law_qa.adapters.persistence.sqlite_chat_repository import SqliteChatRepository
from traffic_law_qa.adapters.reranker.fastembed_reranker_adapter import FastEmbedRerankerAdapter
from traffic_law_qa.adapters.search.qdrant_search_adapter import QdrantSearchAdapter
from traffic_law_qa.adapters.security.google_service_auth import build_internal_http_auth
from traffic_law_qa.adapters.security.google_token_verifier import GoogleTokenVerifierAdapter
from traffic_law_qa.adapters.security.sliding_window_rate_limiter import SlidingWindowRateLimiter
from traffic_law_qa.application.answer_query import AnswerQueryUseCase
from traffic_law_qa.application.manage_chat import ManageChatUseCase
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase
from traffic_law_qa.config.settings import AppSettings
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.query_classifier import QueryClassifier
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.ports.cache_port import AnswerCachePort
from traffic_law_qa.ports.chat_port import ChatRepositoryPort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort
from traffic_law_qa.ports.reranker_port import RerankerPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort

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


def build_dense_embedder(settings: AppSettings) -> DenseEmbeddingPort:
    """Instantiate configured dense embedding adapter."""
    if settings.embedding.provider == "litellm":
        from litellm import embedding as litellm_embedding

        return LiteLLMEmbeddingAdapter(
            model=settings.embedding.model_name,
            dimension=settings.embedding.dimension,
            timeout_seconds=settings.inference.generation.timeout_seconds,
            embedding_fn=litellm_embedding,
        )
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rev = settings.embedding.model_revision
    tokenizer = AutoTokenizer.from_pretrained(settings.embedding.model_name, revision=rev)
    model = AutoModel.from_pretrained(settings.embedding.model_name, revision=rev).to(device).eval()
    return TorchEmbeddingAdapter(
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=settings.embedding.max_length,
        max_texts=settings.embedding.max_texts_per_request,
    )


def _build_cache(settings: AppSettings) -> AnswerCachePort:
    if settings.cache.backend in ("disabled", "memory"):
        return MemoryCacheAdapter(
            version=settings.cache.version,
            ttl_seconds=settings.cache.ttl_seconds,
            enabled=settings.cache.backend == "memory",
        )
    client = redis.from_url(
        settings.cache.redis_url,
        decode_responses=True,
        socket_connect_timeout=settings.cache.socket_timeout_seconds,
        socket_timeout=settings.cache.socket_timeout_seconds,
    )
    return RedisCacheAdapter(
        client=client,
        version=settings.cache.version,
        ttl_seconds=settings.cache.ttl_seconds,
    )


def _build_chat_repository(settings: AppSettings) -> ChatRepositoryPort:
    if settings.database.backend == "postgres":
        assert settings.database.database_url is not None
        repo: ChatRepositoryPort = PostgresChatRepository(
            dsn=settings.database.database_url,
            schema_path=settings.paths.sql_dir / "postgres_chat_schema.sql",
            timeout_seconds=settings.database.connect_timeout_seconds,
        )
    else:
        repo = SqliteChatRepository(
            db_path=settings.database.sqlite_path,
            schema_path=settings.paths.sql_dir / "sqlite_chat_schema.sql",
            timeout_seconds=settings.database.connect_timeout_seconds,
        )
    repo.initialize()
    return repo


def _build_retriever_use_case(
    settings: AppSettings,
    dense: DenseEmbeddingPort,
    qdrant_client: Any,
) -> RetrieveChunksUseCase:
    from fastembed import SparseTextEmbedding

    proto_texts = [t for items in settings.retriever.source_prototypes.values() for t in items]
    router = SourceRouter(
        prototypes=settings.retriever.source_prototypes,
        prototype_embeddings=dense.embed_documents(proto_texts),
        gap=settings.retriever.source_gap,
    )
    reranker: RerankerPort | None = None
    if settings.inference.reranking.enabled:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        reranker = FastEmbedRerankerAdapter(TextCrossEncoder(settings.inference.reranking.model))
    return RetrieveChunksUseCase(
        dense_embedder=dense,
        sparse_embedder=FastEmbedSparseAdapter(
            SparseTextEmbedding(settings.retriever.sparse_model)
        ),
        source_router=router,
        hybrid_search=QdrantSearchAdapter(
            client=qdrant_client,
            collection=settings.retriever.collection,
            prefetch_multiplier=settings.retriever.prefetch_multiplier,
        ),
        reranker=reranker,
        candidate_multiplier=settings.inference.reranking.candidate_multiplier,
        max_candidates=settings.inference.reranking.max_candidates,
        max_top_k=settings.retriever.max_top_k,
        min_specific_results=settings.retriever.min_specific_results,
    )


def _build_agent(settings: AppSettings, retriever: ChunkRetrievalPort) -> LegalAgentPort:
    from litellm import completion as litellm_completion

    gen = settings.inference.generation
    model = LiteLLMGenerationAdapter(
        model=gen.model,
        timeout_seconds=gen.timeout_seconds,
        max_output_tokens=gen.max_output_tokens,
        temperature=gen.temperature,
        num_retries=gen.num_retries,
        completion_fn=litellm_completion,
    )
    return LangGraphAgentAdapter(
        text_model=model,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        max_sub_questions=settings.inference.agent.max_sub_questions,
        max_rewrites=settings.inference.agent.max_rewrites,
        top_k_per_question=settings.inference.agent.top_k_per_question,
    )


def build_production_container(
    settings: AppSettings,
    role: ServiceRole = "unified",
) -> ApplicationContainer:
    """Wire production adapters according to selected deployment role."""
    from qdrant_client import QdrantClient

    closers: list[Callable[[], None]] = []
    limiter = SlidingWindowRateLimiter(enabled=settings.security.rate_limit_enabled)
    verifier = GoogleTokenVerifierAdapter(
        client_id=settings.security.google_client_id,
        timeout_seconds=settings.security.google_auth_timeout_seconds,
    )
    if role == "gateway" or settings.server.deployment_mode == "distributed":
        targets = [
            settings.services.embedder_url,
            settings.services.retriever_url,
            settings.services.agent_url,
        ]
        auth = build_internal_http_auth(settings.security.internal_auth_mode, targets)
        client = httpx.Client(auth=auth, event_hooks={"request": [inject_outbound_request_id]})
        closers.append(client.close)
        dense_port: DenseEmbeddingPort = HttpEmbeddingAdapter(
            client=client,
            base_url=settings.services.embedder_url,
            timeout_seconds=settings.services.embedder_timeout_seconds,
            dimension=settings.embedding.dimension,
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
        retriever_uc = _build_retriever_use_case(settings, dense_port, qdrant)
        retriever_port = retriever_uc
        agent_port = _build_agent(settings, retriever_uc)
        internal_routers = [
            build_internal_router(embedder=dense_port, retriever=retriever_uc, agent=agent_port)
        ]

    cls_examples = [t for items in settings.classifier.prototypes.values() for t in items]
    classifier = QueryClassifier(
        similarity_threshold=settings.classifier.similarity_threshold,
        prototypes=settings.classifier.prototypes,
        prototype_embeddings=dense_port.embed_documents(cls_examples),
        keywords=settings.classifier.keywords,
    )
    answer_uc = AnswerQueryUseCase(
        cache=_build_cache(settings),
        classifier=classifier,
        dense_embedder=dense_port,
        retriever=retriever_port,
        legal_agent=agent_port,
        formatter=LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer),
        out_of_scope_answer=settings.responses.out_of_scope_answer,
        max_query_length=settings.server.max_query_length,
    )
    chat_uc = ManageChatUseCase(
        repository=_build_chat_repository(settings),
        answer_use_case=answer_uc,
        default_title=settings.responses.default_session_title,
    )
    routers = [
        build_query_router(
            query_use_case=answer_uc,
            rate_limiter=limiter,
            query_limit_per_window=settings.security.query_rate_limit_per_minute,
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
    )
    return ApplicationContainer(
        http_app=app,
        answer_use_case=answer_uc,
        close_callbacks=tuple(closers),
    )
