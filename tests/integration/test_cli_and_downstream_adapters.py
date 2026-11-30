"""Integration tests for CLI commands, HTTP downstream clients, auth, sparse adapters."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from traffic_law_qa.adapters.embedding.fastembed_sparse_adapter import FastEmbedSparseAdapter
from traffic_law_qa.adapters.embedding.http_embedding_adapter import HttpEmbeddingAdapter
from traffic_law_qa.adapters.embedding.litellm_embedding_adapter import LiteLLMEmbeddingAdapter
from traffic_law_qa.adapters.llm.http_downstream_adapters import (
    HttpChunkRetrievalAdapter,
    HttpLegalAgentAdapter,
)
from traffic_law_qa.adapters.security.google_service_auth import build_internal_http_auth
from traffic_law_qa.adapters.security.google_token_verifier import GoogleTokenVerifierAdapter
from traffic_law_qa.cli import main as cli_main
from traffic_law_qa.domain.exceptions import (
    AuthenticationError,
    ConfigurationError,
    DependencyUnavailableError,
)
from traffic_law_qa.domain.value_objects import LegalSource


def test_cli_validate_corpus_manifest_latency_and_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_recreate = cli_main(["index", "--recreate"])
    assert rc_recreate == 2

    rc_val = cli_main(["index", "--validate-only"])
    assert rc_val == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["validated_or_indexed_chunks"] > 100

    rc_man = cli_main(["manifest"])
    assert rc_man == 0
    man_out = json.loads(capsys.readouterr().out)
    assert man_out["schema_version"] == 1

    report_path = tmp_path / "baseline.json"
    report = {
        "dataset_sha256": "b" * 64,
        "scorer_version": "heuristic-v1",
        "avg_score": 1.0,
        "total": 10,
        "passed": 10,
        "results": [{"id": f"tc_{i}", "score": 1.0} for i in range(10)],
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    assert cli_main(["check-gate", str(report_path), str(report_path)]) == 0


def test_http_downstream_and_litellm_embedding_adapters() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/encode":
            return httpx.Response(200, json={"embeddings": [[0.6, 0.8]], "dim": 2})
        if request.url.path == "/retrieve":
            return httpx.Response(
                200,
                json={
                    "query": "vượt đèn đỏ",
                    "source_used": "nghi_dinh",
                    "results": [
                        {
                            "chunk_id": "nd_7",
                            "score": 0.9,
                            "loai_van_ban": "nghi_dinh",
                            "so_hieu": "168/2024/NĐ-CP",
                            "dieu_so": 7,
                            "text": "Mức phạt",
                        }
                    ],
                },
            )
        if request.url.path == "/run":
            return httpx.Response(
                200,
                json={"query": "q", "answer": "Đáp án", "citations": ["Điều 7 — 168/2024/NĐ-CP"]},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        emb = HttpEmbeddingAdapter(client, "https://embedder.internal", 5.0, dimension=2)
        assert emb.embed_query("hỏi") == (0.6, 0.8)

        ret = HttpChunkRetrievalAdapter(client, "https://retriever.internal", 5.0)
        res = ret.retrieve("vượt đèn đỏ", top_k=3, source=LegalSource.NGHI_DINH)
        assert res.source == LegalSource.NGHI_DINH
        assert res.results[0].chunk_id == "nd_7"

        ag = HttpLegalAgentAdapter(client, "https://agent.internal", 5.0)
        ans = ag.answer_complex_query("tổng hợp")
        assert ans.citations == ("Điều 7 — 168/2024/NĐ-CP",)

    litellm_emb = LiteLLMEmbeddingAdapter(
        model="text-embedding-004",
        dimension=2,
        timeout_seconds=5.0,
        embedding_fn=lambda **kw: {"data": [{"embedding": [0.3, 0.4]}]},
    )
    assert litellm_emb.embed_query("abc") == (0.3, 0.4)

    class FakeSparseModel:
        def embed(self, texts: list[str]) -> list[Any]:
            import numpy as np

            return [SimpleNamespace(indices=np.array([1, 5]), values=np.array([0.7, 0.2]))]

    sparse = FastEmbedSparseAdapter(FakeSparseModel())
    sq = sparse.embed_query("abc")
    assert sq.indices == (1, 5)


def test_security_auth_adapters_reject_invalid_configs_and_tokens() -> None:
    assert build_internal_http_auth("none", []) is None
    with pytest.raises(ConfigurationError):
        build_internal_http_auth("google", ["http://insecure.local"])
    with pytest.raises(ConfigurationError):
        build_internal_http_auth("unknown", [])

    verifier_unconfigured = GoogleTokenVerifierAdapter(client_id=None)
    with pytest.raises(AuthenticationError):
        verifier_unconfigured.verify_bearer_token("")
    with pytest.raises(DependencyUnavailableError):
        verifier_unconfigured.verify_bearer_token("valid-looking-token")
