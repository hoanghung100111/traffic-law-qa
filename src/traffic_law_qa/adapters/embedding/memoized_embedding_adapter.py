"""Thread-safe LRU memoizing wrapper eliminating duplicate query embeddings."""

from collections import OrderedDict
from collections.abc import Sequence
from threading import Lock

from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort


class MemoizedDenseEmbeddingAdapter:
    """Caches recent single-query dense vectors in RAM across routing, cache, search."""

    def __init__(self, inner: DenseEmbeddingPort, max_entries: int = 256) -> None:
        self._inner = inner
        self._max_entries = max(1, max_entries)
        self._lock = Lock()
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()

    @property
    def dimension(self) -> int:
        """Return vector dimensionality of the underlying embedding model."""
        return self._inner.dimension

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Delegate batch document embedding directly to inner adapter."""
        return self._inner.embed_documents(texts)

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Return memoized query vector or compute once via inner adapter."""
        with self._lock:
            cached = self._cache.get(query)
            if cached is not None:
                self._cache.move_to_end(query)
                return cached

        computed = self._inner.embed_query(query)
        with self._lock:
            self._cache[query] = computed
            self._cache.move_to_end(query)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return computed
