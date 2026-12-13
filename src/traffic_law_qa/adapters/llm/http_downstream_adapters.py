"""HTTP downstream adapters calling internal retriever or agent Cloud Run services."""

from collections.abc import Iterator

import httpx

from traffic_law_qa.domain.entities import Answer, RetrievalResult, RetrievedChunk
from traffic_law_qa.domain.exceptions import DependencyUnavailableError
from traffic_law_qa.domain.value_objects import LegalSource, QueryClass


class HttpChunkRetrievalAdapter:
    """Delegates chunk retrieval over HTTP to an internal retriever service."""

    def __init__(self, client: httpx.Client, base_url: str, timeout_seconds: float) -> None:
        self._client = client
        self._url = f"{base_url.rstrip('/')}/retrieve"
        self._timeout = timeout_seconds

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source: LegalSource | None = None,
    ) -> RetrievalResult:
        """POST /retrieve request mapping JSON results into RetrievalResult."""
        body: dict[str, object] = {"query": query, "top_k": top_k}
        if source is not None:
            body["source"] = str(source)
        try:
            resp = self._client.post(self._url, json=body, timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
            chunks = tuple(
                RetrievedChunk(
                    chunk_id=str(item["chunk_id"]),
                    score=float(item["score"]),
                    loai_van_ban=str(item.get("loai_van_ban", "")),
                    so_hieu=str(item.get("so_hieu", "")),
                    dieu_so=item.get("dieu_so"),
                    dieu_ten=item.get("dieu_ten"),
                    khoan_so=item.get("khoan_so"),
                    muc_phat_tu=item.get("muc_phat_tu"),
                    muc_phat_den=item.get("muc_phat_den"),
                    referenced_dieu=tuple(item.get("referenced_dieu") or ()),
                    text_preview=str(item.get("text_preview", "")),
                    text=str(item.get("text", "")),
                )
                for item in data["results"]
            )
            return RetrievalResult(
                query=str(data.get("query", query)),
                source=LegalSource(str(data.get("source_used", "all"))),
                results=chunks,
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise DependencyUnavailableError("Remote retriever service unavailable") from exc


class HttpLegalAgentAdapter:
    """Delegates complex synthesis over HTTP to an internal agent service."""

    def __init__(self, client: httpx.Client, base_url: str, timeout_seconds: float) -> None:
        self._client = client
        self._url = f"{base_url.rstrip('/')}/run"
        self._timeout = timeout_seconds

    def answer_complex_query(self, query: str) -> Answer:
        """POST /run request returning a grounded complex Answer."""
        try:
            resp = self._client.post(self._url, json={"query": query}, timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
            return Answer(
                query=query,
                answer=str(data["answer"]),
                query_class=QueryClass.COMPLEX_LEGAL,
                citations=tuple(str(c) for c in data.get("citations", ())),
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise DependencyUnavailableError("Remote legal agent service unavailable") from exc

    def stream_complex_query(
        self,
        query: str,
    ) -> tuple[tuple[str, ...], tuple[RetrievedChunk, ...], Iterator[str]]:
        """Delegate complex query over internal HTTP returning citations plus answer stream."""
        ans = self.answer_complex_query(query)
        return ans.citations, (), iter((ans.answer,))
