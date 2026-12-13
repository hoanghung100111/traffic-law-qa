"""Reproducible real-corpus ablation study measuring DBSF, PPR, zero-LLM-grader agent."""

import json
import time
from collections.abc import Iterator, Sequence
from typing import Any

from traffic_law_qa.adapters.embedding.fastembed_dense_adapter import FastEmbedDenseAdapter
from traffic_law_qa.adapters.embedding.fastembed_sparse_adapter import FastEmbedSparseAdapter
from traffic_law_qa.adapters.embedding.memoized_embedding_adapter import (
    MemoizedDenseEmbeddingAdapter,
)
from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.persistence.jsonl_corpus_loader import JsonlCorpusLoader
from traffic_law_qa.adapters.search.corpus_chunk_lookup_adapter import InMemoryCorpusLookupAdapter
from traffic_law_qa.adapters.search.qdrant_index_writer_adapter import QdrantIndexWriterAdapter
from traffic_law_qa.adapters.search.qdrant_search_adapter import QdrantSearchAdapter
from traffic_law_qa.application.index_corpus import IndexCorpusUseCase
from traffic_law_qa.application.retrieve_chunks import RetrieveChunksUseCase
from traffic_law_qa.config.settings import AppSettings
from traffic_law_qa.domain.answer_formatter import LegalAnswerFormatter
from traffic_law_qa.domain.entities import CorpusChunk
from traffic_law_qa.domain.evaluation_scorer import EvaluationScorer
from traffic_law_qa.domain.legal_reference_graph import LegalReferenceGraph
from traffic_law_qa.domain.source_router import SourceRouter
from traffic_law_qa.domain.value_objects import EvalCaseSpec, QueryClass
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort, SparseEmbeddingPort
from traffic_law_qa.rag_wiring import build_query_analyzer, build_structural_booster

ABLATION_DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def run_ablation_benchmark(
    settings: AppSettings,
    simulated_llm_rtt_seconds: float = 0.25,
    dense_override: DenseEmbeddingPort | None = None,
    sparse_override: SparseEmbeddingPort | None = None,
    corpus_override: Sequence[CorpusChunk] | None = None,
) -> dict[str, Any]:
    """Index corpus chunks in Qdrant memory comparing progressive RAG plus agent stages."""
    from qdrant_client import QdrantClient

    corpus = (
        list(corpus_override)
        if corpus_override is not None
        else JsonlCorpusLoader(
            settings.paths.law_chunks_path,
            settings.paths.decree_chunks_path,
            ocr_replacements=settings.lexicon.ocr_normalizations,
        ).load_all()
    )
    if dense_override is not None:
        dense: DenseEmbeddingPort = dense_override
    else:
        from fastembed import TextEmbedding

        onnx_dense = TextEmbedding(model_name=ABLATION_DENSE_MODEL)
        dim = len(next(iter(onnx_dense.embed(["probe"]))).tolist())
        dense = MemoizedDenseEmbeddingAdapter(
            FastEmbedDenseAdapter(model=onnx_dense, dimension=dim, max_texts=256)
        )

    if sparse_override is not None:
        sparse: SparseEmbeddingPort = sparse_override
    else:
        from fastembed import SparseTextEmbedding

        sparse = FastEmbedSparseAdapter(SparseTextEmbedding(settings.retriever.sparse_model))

    qdrant = QdrantClient(":memory:")
    collection = "ablation_traffic_law"
    IndexCorpusUseCase(
        dense_embedder=dense,
        sparse_embedder=sparse,
        index_writer=QdrantIndexWriterAdapter(qdrant, collection),
        batch_size=128,
    ).index(corpus)

    proto_texts = [t for items in settings.retriever.source_prototypes.values() for t in items]
    router = SourceRouter(
        prototypes=settings.retriever.source_prototypes,
        prototype_embeddings=dense.embed_documents(proto_texts),
        gap=settings.retriever.source_gap,
    )
    search_rrf = QdrantSearchAdapter(qdrant, collection, prefetch_multiplier=3, fusion_mode="rrf")
    search_dbsf = QdrantSearchAdapter(qdrant, collection, prefetch_multiplier=3, fusion_mode="dbsf")
    analyzer = build_query_analyzer(settings)
    booster = build_structural_booster(settings)
    graph = LegalReferenceGraph.from_corpus(corpus)
    lookup = InMemoryCorpusLookupAdapter(corpus)

    raw_cases = json.loads(settings.paths.eval_cases_path.read_text(encoding="utf-8"))
    legal_cases = [
        EvalCaseSpec(
            case_id=str(item["id"]),
            query=str(item["query"]),
            expected_path=str(item["path"]),
            expected_chunk_ids=tuple(str(c) for c in item.get("expected_chunk_ids", ())),
            expected_dieu=tuple(int(d) for d in item.get("expected_dieu", ())),
            expected_so_hieu=str(item.get("expected_so_hieu", "")),
            expected_phat_tu=item.get("expected_phat_tu"),
            expected_phat_den=item.get("expected_phat_den"),
        )
        for item in raw_cases
        if item["path"] != "out_of_scope"
    ]

    stages_cfg = (
        ("0_baseline_hybrid_rrf", RetrieveChunksUseCase(dense, sparse, router, search_rrf)),
        (
            "1_plus_query_expansion",
            RetrieveChunksUseCase(dense, sparse, router, search_dbsf, query_analyzer=analyzer),
        ),
        (
            "2_plus_structural_booster",
            RetrieveChunksUseCase(
                dense,
                sparse,
                router,
                search_dbsf,
                query_analyzer=analyzer,
                structural_booster=booster,
            ),
        ),
        (
            "3_plus_reference_graph",
            RetrieveChunksUseCase(
                dense,
                sparse,
                router,
                search_dbsf,
                query_analyzer=analyzer,
                structural_booster=booster,
                reference_graph=graph,
                chunk_lookup=lookup,
                max_expanded_chunks=2,
            ),
        ),
    )

    formatter = LegalAnswerFormatter(no_chunks_message=settings.responses.no_chunks_answer)
    stage_reports: dict[str, Any] = {}
    for name, uc in stages_cfg:
        hits, recalls, mrrs, ndcgs, end_scores, latencies = [], [], [], [], [], []
        for spec in legal_cases:
            t0 = time.perf_counter()
            res = uc.retrieve(spec.query, top_k=5)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            cids = [c.chunk_id for c in res.results]
            ir = EvaluationScorer.compute_retrieval_metrics(cids, spec.expected_chunk_ids, k=5)
            hits.append(ir.hit_at_1)
            recalls.append(ir.recall_at_k)
            mrrs.append(ir.mrr_at_k)
            ndcgs.append(ir.ndcg_at_k)
            ans = formatter.format_direct_answer(
                spec.query,
                res.results,
                QueryClass(spec.expected_path),
            )
            scored = EvaluationScorer.score_case(
                spec=spec,
                actual_path=spec.expected_path,
                answer=ans.answer,
                citations=ans.citations,
                cache_hit=False,
            )
            end_scores.append(round(scored.score, 4))

        n = len(legal_cases)
        stage_reports[name] = {
            "cases": n,
            "hit_at_1": round(sum(hits) / n, 4),
            "recall_at_5": round(sum(recalls) / n, 4),
            "mrr_at_5": round(sum(mrrs) / n, 4),
            "ndcg_at_5": round(sum(ndcgs) / n, 4),
            "grounding_score": round(sum(end_scores) / n, 4),
            "retrieval_p50_ms": EvaluationScorer.percentile(latencies, 0.50),
            "retrieval_p95_ms": EvaluationScorer.percentile(latencies, 0.95),
            "per_case_scores": end_scores,
        }

    full_retriever = stages_cfg[-1][1]
    agent_comparison = _benchmark_agent_modes(
        settings=settings,
        retriever=full_retriever,
        rtt_seconds=simulated_llm_rtt_seconds,
    )
    qdrant.close()
    return {
        "corpus_chunks": len(corpus),
        "dense_model": ABLATION_DENSE_MODEL,
        "sparse_model": settings.retriever.sparse_model,
        "retrieval_ablation": stage_reports,
        "agent_latency_ablation": agent_comparison,
    }


def _benchmark_agent_modes(
    settings: AppSettings,
    retriever: RetrieveChunksUseCase,
    rtt_seconds: float,
) -> dict[str, Any]:
    class SimulatedCloudModel:
        def __init__(self) -> None:
            self.calls = 0
            self._grade_round = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            time.sleep(rtt_seconds)
            if "sub_questions" in prompt:
                return json.dumps(
                    {
                        "sub_questions": [
                            "xe máy vượt đèn đỏ phạt bao nhiêu",
                            "xe máy nồng độ cồn kịch khung",
                            "xe máy kẹp 3 không mũ",
                        ]
                    },
                    ensure_ascii=False,
                )
            if "JSON object" in prompt and "boolean" in prompt:
                self._grade_round += 1
                if self._grade_round == 1:
                    return (
                        '{"0": [true, false, false], '
                        '"1": [false, false, false], "2": [false, false, false]}'
                    )
                return (
                    '{"0": [true, false, false], '
                    '"1": [true, false, false], "2": [true, false, false]}'
                )
            if "JSON object" in prompt and "câu hỏi mới" in prompt:
                return json.dumps(
                    {
                        "0": "người điều khiển xe mô tô vi phạm nồng độ cồn vượt 80 miligam",
                        "1": "người điều khiển xe mô tô chở từ 03 người không đội mũ bảo hiểm",
                    },
                    ensure_ascii=False,
                )
            if "JSON array" in prompt:
                self._grade_round += 1
                if self._grade_round in (2, 3):
                    return "[false, false, false]"
                return "[true, false, false]"
            if "Câu hỏi cần viết lại" in prompt:
                return "người điều khiển xe mô tô vi phạm quy tắc giao thông Nghị định 168"
            return "Tổng hợp mức phạt theo Điều 7 Nghị định 168/2024/NĐ-CP."

        def generate_stream(self, prompt: str) -> Iterator[str]:
            yield self.generate(prompt)

    query = "xe máy vừa say rượu vừa vượt đèn đỏ vừa không mũ phạt sao"
    sequential_prompts = {
        k: v for k, v in settings.prompts.items() if k not in ("batch_grader", "batch_rewriter")
    }
    seq_model = SimulatedCloudModel()
    seq_agent = LangGraphAgentAdapter(
        text_model=seq_model,
        retriever=retriever,
        prompts=sequential_prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        max_sub_questions=3,
        max_rewrites=1,
        top_k_per_question=3,
    )
    t0 = time.perf_counter()
    seq_agent.answer_complex_query(query)
    seq_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    batch_model = SimulatedCloudModel()
    batch_agent = LangGraphAgentAdapter(
        text_model=batch_model,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        max_sub_questions=3,
        max_rewrites=1,
        top_k_per_question=3,
    )
    t1 = time.perf_counter()
    batch_agent.answer_complex_query(query)
    batch_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    fast_model = SimulatedCloudModel()
    fast_agent = LangGraphAgentAdapter(
        text_model=fast_model,
        retriever=retriever,
        prompts=settings.prompts,
        insufficient_evidence_answer=settings.responses.insufficient_evidence_answer,
        max_sub_questions=3,
        max_rewrites=1,
        top_k_per_question=3,
        deterministic_decompose=True,
        score_grader_threshold=0.35,
    )
    t2 = time.perf_counter()
    fast_agent.answer_complex_query(query)
    fast_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    denom = max(seq_ms, 0.01)
    return {
        "simulated_provider_rtt_ms": round(rtt_seconds * 1000.0, 1),
        "sequential_agent": {"llm_calls": seq_model.calls, "total_ms": seq_ms},
        "parallel_batched_agent": {"llm_calls": batch_model.calls, "total_ms": batch_ms},
        "zero_llm_grader_agent": {"llm_calls": fast_model.calls, "total_ms": fast_ms},
        "latency_reduction_pct": round((1.0 - (batch_ms / denom)) * 100.0, 2),
        "llm_call_reduction_pct": round((1.0 - (batch_model.calls / seq_model.calls)) * 100.0, 2),
        "zero_llm_grader_latency_reduction_pct": round((1.0 - (fast_ms / denom)) * 100.0, 2),
        "zero_llm_grader_call_reduction_pct": round(
            (1.0 - (fast_model.calls / seq_model.calls)) * 100.0, 2
        ),
    }
