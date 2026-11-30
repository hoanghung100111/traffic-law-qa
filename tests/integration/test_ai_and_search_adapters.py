"""Integration tests for LiteLLM, Qdrant, FastEmbed reranker, LangGraph adapters."""

from types import SimpleNamespace
from typing import Any

import pytest

from traffic_law_qa.adapters.llm.langgraph_agent_adapter import LangGraphAgentAdapter
from traffic_law_qa.adapters.llm.litellm_generation_adapter import LiteLLMGenerationAdapter
from traffic_law_qa.adapters.reranker.fastembed_reranker_adapter import FastEmbedRerankerAdapter
from traffic_law_qa.adapters.search.qdrant_index_writer_adapter import QdrantIndexWriterAdapter
from traffic_law_qa.adapters.search.qdrant_search_adapter import QdrantSearchAdapter
from traffic_law_qa.domain.entities import IndexRecord, RetrievalResult, RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError
from traffic_law_qa.domain.value_objects import LegalSource, QueryClass, SparseQuery


def test_litellm_generation_adapter_validates_and_wraps_errors() -> None:
    def fake_completion(**kwargs: Any) -> Any:
        assert kwargs["model"] == "gemini/gemini-2.0-flash-lite"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" Câu trả lời chuẩn "))]
        )

    adapter = LiteLLMGenerationAdapter(
        model="gemini/gemini-2.0-flash-lite",
        timeout_seconds=15.0,
        max_output_tokens=512,
        temperature=0.0,
        num_retries=1,
        completion_fn=fake_completion,
    )
    assert adapter.generate("Xin chào") == "Câu trả lời chuẩn"

    def failing_completion(**kwargs: Any) -> Any:
        raise RuntimeError("API quota exceeded")

    broken = LiteLLMGenerationAdapter(
        model="gemini/gemini-2.0-flash-lite",
        timeout_seconds=15.0,
        max_output_tokens=512,
        temperature=0.0,
        num_retries=0,
        completion_fn=failing_completion,
    )
    with pytest.raises(DependencyUnavailableError):
        broken.generate("Xin chào")


def test_fastembed_reranker_adapter_sorts_and_validates_scores() -> None:
    class FakeCrossEncoder:
        def rerank(self, query: str, texts: list[str]) -> list[float]:
            return [0.1, 0.95]

    reranker = FastEmbedRerankerAdapter(model=FakeCrossEncoder())
    c1 = RetrievedChunk(chunk_id="c1", score=0.8, text="Đoạn 1")
    c2 = RetrievedChunk(chunk_id="c2", score=0.5, text="Đoạn 2")
    ranked = reranker.rerank("hỏi", [c1, c2])
    assert [c.chunk_id for c in ranked] == ["c2", "c1"]
    assert ranked[0].score == 0.95


def test_qdrant_search_and_index_writer_adapters() -> None:
    class FakeQdrantClient:
        def __init__(self) -> None:
            self.exists = False
            self.upserted: list[Any] = []

        def collection_exists(self, name: str) -> bool:
            return self.exists

        def create_collection(self, **kwargs: Any) -> None:
            self.exists = True

        def upsert(self, collection_name: str, points: list[Any]) -> None:
            self.upserted.extend(points)

        def query_points(self, **kwargs: Any) -> Any:
            point = SimpleNamespace(
                score=0.88,
                payload={
                    "chunk_id": "nd_7",
                    "loai_van_ban": "nghi_dinh",
                    "so_hieu": "168/2024/NĐ-CP",
                    "dieu_so": 7,
                    "khoan_so": 3,
                    "muc_phat_tu": 800000,
                    "muc_phat_den": 1000000,
                    "text": "Vượt đèn đỏ",
                },
            )
            return SimpleNamespace(points=[point])

        def get_collection(self, name: str) -> Any:
            return SimpleNamespace(points_count=42)

    qdrant = FakeQdrantClient()
    writer = QdrantIndexWriterAdapter(client=qdrant, collection="traffic_v1")
    writer.create_fresh_collection(dimension=2)
    with pytest.raises(ValidationError):
        writer.create_fresh_collection(dimension=2)

    writer.write_batch(
        [
            IndexRecord(
                chunk_id="nd_7",
                point_id=123,
                payload={"chunk_id": "nd_7"},
                dense=(0.5, 0.5),
                sparse=SparseQuery(indices=(1,), values=(0.9,)),
            )
        ]
    )
    assert len(qdrant.upserted) == 1

    search = QdrantSearchAdapter(client=qdrant, collection="traffic_v1")
    chunks = search.search(
        dense=(0.5, 0.5),
        sparse=SparseQuery(indices=(1,), values=(0.9,)),
        source=LegalSource.NGHI_DINH,
        top_k=3,
    )
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "nd_7"
    assert search.count_points() == 42


def test_langgraph_agent_adapter_executes_state_graph() -> None:
    class FakeModel:
        def __init__(self) -> None:
            self._items = [
                '{"sub_questions": ["mức phạt vượt đèn đỏ"]}',
                "[true]",
                "Phạt từ 800.000 đến 1.000.000 đồng theo Điều 7 Khoản 3.",
            ]

        def generate(self, prompt: str) -> str:
            return self._items.pop(0)

    class FakeRetriever:
        def retrieve(
            self,
            query: str,
            top_k: int = 5,
            source: LegalSource | None = None,
        ) -> RetrievalResult:
            chunk = RetrievedChunk(
                chunk_id="nd_7",
                score=0.9,
                loai_van_ban="nghi_dinh",
                so_hieu="168/2024/NĐ-CP",
                dieu_so=7,
                khoan_so=3,
                muc_phat_tu=800000,
                muc_phat_den=1000000,
                text="Vượt đèn đỏ",
            )
            return RetrievalResult(query=query, source=LegalSource.ALL, results=(chunk,))

    adapter = LangGraphAgentAdapter(
        text_model=FakeModel(),
        retriever=FakeRetriever(),
        prompts={
            "decomposer": "Decompose",
            "grader": "Grade",
            "rewriter": "Rewrite",
            "synthesizer": "Synthesize",
        },
        insufficient_evidence_answer="Thiếu căn cứ",
        max_sub_questions=4,
        max_rewrites=2,
        top_k_per_question=3,
    )
    ans = adapter.answer_complex_query("vừa vượt đèn đỏ vừa không đội mũ")
    assert ans.query_class == QueryClass.COMPLEX_LEGAL
    assert ans.citations == ("Điều 7 Khoản 3 — 168/2024/NĐ-CP",)


def test_torch_embedding_adapter_mean_pools_and_normalizes() -> None:
    import torch

    from traffic_law_qa.adapters.embedding.torch_embedding_adapter import TorchEmbeddingAdapter

    class TinyEncoding(dict[str, Any]):
        def to(self, device: str) -> "TinyEncoding":
            return self

    class TinyTokenizer:
        def __call__(self, texts: list[str], **kwargs: Any) -> TinyEncoding:
            batch = len(texts)
            return TinyEncoding(
                input_ids=torch.ones((batch, 3), dtype=torch.long),
                attention_mask=torch.ones((batch, 3), dtype=torch.long),
            )

    class TinyModel:
        config = SimpleNamespace(hidden_size=4)

        def __call__(self, **kwargs: Any) -> Any:
            batch = kwargs["input_ids"].shape[0]
            return SimpleNamespace(last_hidden_state=torch.ones((batch, 3, 4), dtype=torch.float32))

    adapter = TorchEmbeddingAdapter(tokenizer=TinyTokenizer(), model=TinyModel(), device="cpu")
    assert adapter.dimension == 4
    vec = adapter.embed_query("vượt đèn đỏ")
    assert len(vec) == 4
    assert abs(sum(v * v for v in vec) - 1.0) < 1e-5
