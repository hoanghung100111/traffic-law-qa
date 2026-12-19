"""RAG component wiring assembling embedders, structural boosters, PPR graph, agent."""

import hashlib
import logging
from collections.abc import Callable
from typing import Any

import redis

from traffic_law_qa.adapters.cache.memory_cache_adapter import MemoryCacheAdapter
from traffic_law_qa.adapters.cache.redis_cache_adapter import RedisCacheAdapter
from traffic_law_qa.adapters.cache.tiered_cache_adapter import (
    DistributedGuardedSemanticCache,
    TieredAnswerCacheAdapter,
)
from traffic_law_qa.adapters.embedding.fastembed_dense_adapter import FastEmbedDenseAdapter
from traffic_law_qa.adapters.embedding.fastembed_sparse_adapter import FastEmbedSparseAdapter
from traffic_law_qa.adapters.embedding.litellm_embedding_adapter import LiteLLMEmbeddingAdapter
from traffic_law_qa.adapters.embedding.memoized_embedding_adapter import (
    MemoizedDenseEmbeddingAdapter,
)
from traffic_law_qa.adapters.embedding.torch_embedding_adapter import TorchEmbeddingAdapter
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.llm.litellm_generation_adapter import LiteLLMGenerationAdapter
from traffic_law_qa.adapters.persistence.jsonl_corpus_loader import JsonlCorpusLoader
from traffic_law_qa.adapters.reranker.fastembed_reranker_adapter import FastEmbedRerankerAdapter
from traffic_law_qa.adapters.reranker.gated_reranker_adapter import GatedRerankerAdapter
from traffic_law_qa.adapters.search.corpus_chunk_lookup_adapter import InMemoryCorpusLookupAdapter
from traffic_law_qa.adapters.search.qdrant_search_adapter import QdrantSearchAdapter
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase
from traffic_law_qa.config.settings import AppSettings
from traffic_law_qa.domain.legal_query_analyzer import LegalQueryAnalyzer
from traffic_law_qa.domain.legal_reference_graph import LegalReferenceGraph
from traffic_law_qa.domain.semantic_cache import GuardedSemanticCache
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.structural_booster import BoostWeights, StructuralBooster
from traffic_law_qa.ports.cache_port import AnswerCachePort
from traffic_law_qa.ports.corpus_graph_port import ChunkLookupPort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import TextGenerationPort
from traffic_law_qa.ports.reranker_port import RerankerPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort

logger = logging.getLogger(__name__)


def build_query_analyzer(settings: AppSettings) -> LegalQueryAnalyzer:
    """Build domain LegalQueryAnalyzer from externalized lexicon settings."""
    lex = settings.lexicon
    return LegalQueryAnalyzer(
        colloquial_expansions=lex.colloquial_expansions,
        vehicle_keywords=lex.vehicle_keywords,
        vehicle_decree_articles=lex.vehicle_decree_articles,
        intent_keywords=lex.intent_keywords,
    )


def build_structural_booster(settings: AppSettings) -> StructuralBooster | None:
    """Build StructuralBooster when enabled in retriever settings."""
    cfg = settings.retriever.boosting
    if not cfg.enabled:
        return None
    return StructuralBooster(
        vehicle_decree_articles=settings.lexicon.vehicle_decree_articles,
        weights=BoostWeights(
            explicit_dieu_boost=cfg.explicit_dieu_boost,
            explicit_khoan_boost=cfg.explicit_khoan_boost,
            vehicle_match_boost=cfg.vehicle_match_boost,
            vehicle_mismatch_penalty=cfg.vehicle_mismatch_penalty,
            fine_field_boost=cfg.fine_field_boost,
            lexical_overlap_weight=cfg.lexical_overlap_weight,
        ),
    )


def build_dense_embedder(settings: AppSettings) -> DenseEmbeddingPort:
    """Instantiate configured dense embedding adapter wrapped with query memoization."""
    if settings.embedding.provider == "fastembed":
        from fastembed import TextEmbedding

        onnx_model = TextEmbedding(model_name=settings.embedding.model_name)
        sample_dim = len(next(iter(onnx_model.embed(["probe"]))).tolist())
        raw_fast: DenseEmbeddingPort = FastEmbedDenseAdapter(
            model=onnx_model,
            dimension=sample_dim,
            max_texts=settings.embedding.max_texts_per_request,
        )
        return MemoizedDenseEmbeddingAdapter(raw_fast)
    if settings.embedding.provider == "litellm":
        from litellm import embedding as litellm_embedding

        raw_cloud: DenseEmbeddingPort = LiteLLMEmbeddingAdapter(
            model=settings.embedding.model_name,
            dimension=settings.embedding.dimension,
            timeout_seconds=settings.inference.generation.timeout_seconds,
            embedding_fn=litellm_embedding,
        )
        return MemoizedDenseEmbeddingAdapter(raw_cloud)
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rev = settings.embedding.model_revision
    tokenizer = AutoTokenizer.from_pretrained(settings.embedding.model_name, revision=rev)
    model = AutoModel.from_pretrained(settings.embedding.model_name, revision=rev).to(device).eval()
    raw_torch: DenseEmbeddingPort = TorchEmbeddingAdapter(
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=settings.embedding.max_length,
        max_texts=settings.embedding.max_texts_per_request,
    )
    return MemoizedDenseEmbeddingAdapter(raw_torch)


def build_retriever_use_case(
    settings: AppSettings,
    dense: DenseEmbeddingPort,
    qdrant_client: Any,
    analyzer: LegalQueryAnalyzer,
) -> RetrieveChunksUseCase:
    """Assemble RetrieveChunksUseCase with DBSF fusion, boost, gated rerank, PPR graph."""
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

        raw_reranker = FastEmbedRerankerAdapter(
            TextCrossEncoder(settings.inference.reranking.model)
        )
        gate_cfg = settings.retriever.rerank_gate
        reranker = GatedRerankerAdapter(
            inner=raw_reranker,
            fast_exit_enabled=gate_cfg.fast_exit_enabled,
            fast_exit_margin=gate_cfg.fast_exit_margin,
        )
    graph: LegalReferenceGraph | None = None
    lookup: ChunkLookupPort | None = None
    graph_cfg = settings.retriever.graph_expansion
    if graph_cfg.enabled:
        law_ok = settings.paths.law_chunks_path.is_file()
        decree_ok = settings.paths.decree_chunks_path.is_file()
        if law_ok and decree_ok:
            corpus = JsonlCorpusLoader(
                settings.paths.law_chunks_path,
                settings.paths.decree_chunks_path,
                ocr_replacements=settings.lexicon.ocr_normalizations,
            ).load_all()
            graph = LegalReferenceGraph.from_corpus(corpus)
            lookup = InMemoryCorpusLookupAdapter(corpus)
            logger.info("Loaded LegalReferenceGraph (%d chunks) for PPR expansion", len(corpus))
        else:
            logger.error(
                "Degraded mode: graph_expansion enabled but corpus files missing "
                "(law=%s, decree=%s); PPR and reference graph disabled",
                law_ok,
                decree_ok,
            )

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
            fusion_mode=settings.retriever.fusion_mode,
            quantization_rescore=settings.retriever.quantization != "none",
        ),
        reranker=reranker,
        query_analyzer=analyzer,
        structural_booster=build_structural_booster(settings),
        reference_graph=graph,
        chunk_lookup=lookup,
        max_expanded_chunks=graph_cfg.max_expanded_chunks,
        candidate_multiplier=settings.inference.reranking.candidate_multiplier,
        max_candidates=settings.inference.reranking.max_candidates,
        max_top_k=settings.retriever.max_top_k,
        min_specific_results=settings.retriever.min_specific_results,
        ppr_damping=graph_cfg.ppr_damping,
        ppr_iterations=graph_cfg.ppr_iterations,
    )


def build_text_generator(
    settings: AppSettings,
    model_override: str | None = None,
    *,
    thinking_mode: str = "disabled",
) -> TextGenerationPort:
    """Instantiate LiteLLM generator with async streaming, isolated fallback, & thinking mode."""
    from litellm import acompletion as litellm_acompletion
    from litellm import completion as litellm_completion

    gen = settings.inference.generation
    selected_model = (model_override or "").strip() or gen.model
    return LiteLLMGenerationAdapter(
        model=selected_model,
        timeout_seconds=gen.timeout_seconds,
        max_output_tokens=gen.max_output_tokens,
        temperature=gen.temperature,
        num_retries=gen.num_retries,
        completion_fn=litellm_completion,
        acompletion_fn=litellm_acompletion,
        fallback_model=gen.fallback_model,
        api_base=gen.api_base,
        thinking_mode="enabled" if thinking_mode == "enabled" else "disabled",
    )


def build_agent_adapter(
    settings: AppSettings,
    retriever: ChunkRetrievalPort,
    text_model: TextGenerationPort | None = None,
) -> LangGraphAgentAdapter:
    """Assemble LangGraphAgentAdapter with adaptive thinking enabled for HARD queries."""
    model = text_model or build_text_generator(settings, thinking_mode="enabled")
    ag_cfg = settings.inference.agent
    return LangGraphAgentAdapter(
        text_model=model,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        max_sub_questions=ag_cfg.max_sub_questions,
        max_rewrites=ag_cfg.max_rewrites,
        top_k_per_question=ag_cfg.top_k_per_question,
        deterministic_decompose=ag_cfg.deterministic_decompose,
        score_grader_threshold=ag_cfg.score_grader_threshold,
        max_context_tokens=settings.inference.generation.max_context_tokens,
    )


def compute_corpus_digest(settings: AppSettings) -> str:
    """Compute short deterministic SHA-256 fingerprint of active corpus artifacts."""
    hasher = hashlib.sha256()
    for path in (settings.paths.law_chunks_path, settings.paths.decree_chunks_path):
        if path.is_file():
            hasher.update(path.read_bytes())
        else:
            hasher.update(f"missing:{path.name}".encode())
    return hasher.hexdigest()[:8]


def build_cache_stack(
    settings: AppSettings,
    closers: list[Callable[[], None]],
) -> tuple[AnswerCachePort, GuardedSemanticCache, Any | None]:
    """Assemble versioned L1/L2 exact cache, distributed semantic cache, Redis client."""
    prompt_sig = hashlib.sha256(settings.prompts.get("synthesizer", "").encode()).hexdigest()[:8]
    corpus_sig = compute_corpus_digest(settings)
    model_key = (
        f"{settings.embedding.model_name}:{settings.inference.generation.model}:"
        f"{settings.retriever.collection}:{corpus_sig}"
    )
    model_sig = hashlib.sha256(model_key.encode()).hexdigest()[:8]
    ns = f"{settings.cache.version}:{model_sig}:{prompt_sig}"

    redis_client: Any | None = None
    if settings.cache.backend == "redis":
        redis_client = redis.from_url(
            settings.cache.redis_url,
            decode_responses=True,
            socket_connect_timeout=settings.cache.socket_timeout_seconds,
            socket_timeout=settings.cache.socket_timeout_seconds,
        )
        closers.append(redis_client.close)

    if settings.cache.backend in ("disabled", "memory") or redis_client is None:
        exact: AnswerCachePort = MemoryCacheAdapter(
            version=ns,
            ttl_seconds=settings.cache.ttl_seconds,
            enabled=settings.cache.backend == "memory",
            max_entries=max(1024, settings.cache.l1_max_entries),
        )
    else:
        l1 = MemoryCacheAdapter(
            version=ns,
            ttl_seconds=min(settings.cache.ttl_seconds, settings.cache.l1_ttl_seconds),
            enabled=True,
            max_entries=settings.cache.l1_max_entries,
        )
        l2 = RedisCacheAdapter(
            client=redis_client,
            version=ns,
            ttl_seconds=settings.cache.ttl_seconds,
            ttl_jitter_ratio=settings.cache.ttl_jitter_ratio,
        )
        exact = TieredAnswerCacheAdapter(l1_cache=l1, l2_cache=l2)

    sem: GuardedSemanticCache = DistributedGuardedSemanticCache(
        redis_client=redis_client,
        version=ns,
        similarity_threshold=settings.cache.semantic_threshold,
        ttl_seconds=settings.cache.ttl_seconds,
        enabled=settings.cache.backend != "disabled" and settings.cache.semantic_enabled,
    )
    return exact, sem, redis_client
