"""RAG component wiring assembling embedders, structural boosters, graph, agent."""

from typing import Any

from traffic_law_qa.adapters.embedding.fastembed_dense_adapter import FastEmbedDenseAdapter
from traffic_law_qa.adapters.embedding.fastembed_sparse_adapter import FastEmbedSparseAdapter
from traffic_law_qa.adapters.embedding.litellm_embedding_adapter import LiteLLMEmbeddingAdapter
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
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.structural_booster import BoostWeights, StructuralBooster
from traffic_law_qa.ports.corpus_graph_port import ChunkLookupPort
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort
from traffic_law_qa.ports.llm_port import LegalAgentPort
from traffic_law_qa.ports.reranker_port import RerankerPort
from traffic_law_qa.ports.search_port import ChunkRetrievalPort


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
    """Instantiate configured dense embedding adapter."""
    if settings.embedding.provider == "fastembed":
        from fastembed import TextEmbedding

        onnx_model = TextEmbedding(model_name=settings.embedding.model_name)
        sample_dim = len(next(iter(onnx_model.embed(["probe"]))).tolist())
        return FastEmbedDenseAdapter(
            model=onnx_model,
            dimension=sample_dim,
            max_texts=settings.embedding.max_texts_per_request,
        )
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


def build_retriever_use_case(
    settings: AppSettings,
    dense: DenseEmbeddingPort,
    qdrant_client: Any,
    analyzer: LegalQueryAnalyzer,
) -> RetrieveChunksUseCase:
    """Assemble RetrieveChunksUseCase with boost, gated rerank, reference graph."""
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
    if settings.retriever.graph_expansion.enabled and settings.paths.law_chunks_path.is_file():
        corpus = JsonlCorpusLoader(
            settings.paths.law_chunks_path,
            settings.paths.decree_chunks_path,
            ocr_replacements=settings.lexicon.ocr_normalizations,
        ).load_all()
        graph = LegalReferenceGraph.from_corpus(corpus)
        lookup = InMemoryCorpusLookupAdapter(corpus)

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
        query_analyzer=analyzer,
        structural_booster=build_structural_booster(settings),
        reference_graph=graph,
        chunk_lookup=lookup,
        max_expanded_chunks=settings.retriever.graph_expansion.max_expanded_chunks,
        candidate_multiplier=settings.inference.reranking.candidate_multiplier,
        max_candidates=settings.retriever.reranking.max_candidates
        if hasattr(settings.retriever, "reranking")
        else settings.inference.reranking.max_candidates,
        max_top_k=settings.retriever.max_top_k,
        min_specific_results=settings.retriever.min_specific_results,
    )


def build_agent_adapter(settings: AppSettings, retriever: ChunkRetrievalPort) -> LegalAgentPort:
    """Assemble parallel-batched LangGraphAgentAdapter backed by LiteLLM."""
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
