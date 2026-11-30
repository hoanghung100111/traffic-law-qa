"""HTTP dense embedding client adapter for distributed Cloud Run deployments."""

from collections.abc import Sequence

import httpx

from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError


class HttpEmbeddingAdapter:
    """Delegates dense text encoding to an internal HTTP embedder service."""

    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        timeout_seconds: float,
        dimension: int = 1024,
    ) -> None:
        self._client = client
        self._url = f"{base_url.rstrip('/')}/encode"
        self._timeout = timeout_seconds
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Return configured vector dimension."""
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """POST texts to downstream /encode endpoint validating response contract."""
        if not texts:
            raise ValidationError("Texts cannot be empty")
        try:
            response = self._client.post(
                self._url,
                json={"texts": list(texts)},
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
            raw_embeddings = payload["embeddings"]
            if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
                raise ValueError("Downstream embedding count mismatch")
            return [tuple(float(v) for v in row) for row in raw_embeddings]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise DependencyUnavailableError("Remote embedder service unavailable") from exc

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Encode one query via downstream HTTP embedder."""
        return self.embed_documents([query])[0]
