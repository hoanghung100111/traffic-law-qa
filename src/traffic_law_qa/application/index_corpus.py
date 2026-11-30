"""Application use case validating legal corpus records before batch indexing."""

import math
from collections.abc import Sequence

from traffic_law_qa.domain.corpus_normalizer import CorpusNormalizer
from traffic_law_qa.domain.entities import CorpusChunk, IndexRecord
from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.ports.embedding_port import DenseEmbeddingPort, SparseEmbeddingPort
from traffic_law_qa.ports.search_port import IndexWriterPort


class IndexCorpusUseCase:
    """Validates normalized chunks, generates hybrid vectors, writes to fresh collection."""

    def __init__(
        self,
        dense_embedder: DenseEmbeddingPort,
        sparse_embedder: SparseEmbeddingPort,
        index_writer: IndexWriterPort,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValidationError("Batch size must be positive")
        self._dense = dense_embedder
        self._sparse = sparse_embedder
        self._writer = index_writer
        self._batch_size = batch_size

    def index(self, chunks: Sequence[CorpusChunk]) -> int:
        """Validate all corpus chunks, create fresh collection, index every batch."""
        CorpusNormalizer.validate_chunks(chunks)
        expected_dim = self._dense.dimension
        if expected_dim < 1:
            raise ValidationError("Embedding dimension must be positive")
        self._writer.create_fresh_collection(expected_dim)

        indexed_total = 0
        for offset in range(0, len(chunks), self._batch_size):
            batch = chunks[offset : offset + self._batch_size]
            texts = [item.text for item in batch]
            dense_vecs = self._dense.embed_documents(texts)
            sparse_vecs = self._sparse.embed_documents(texts)
            if len(dense_vecs) != len(batch) or len(sparse_vecs) != len(batch):
                raise ValidationError("Encoder output count differs from batch size")

            records: list[IndexRecord] = []
            for chunk, dense, sparse in zip(batch, dense_vecs, sparse_vecs, strict=True):
                if len(dense) != expected_dim or not all(math.isfinite(val) for val in dense):
                    raise ValidationError(f"Invalid dense vector for chunk {chunk.chunk_id}")
                if (
                    len(sparse.indices) != len(sparse.values)
                    or len(set(sparse.indices)) != len(sparse.indices)
                    or any(idx < 0 for idx in sparse.indices)
                    or not all(math.isfinite(val) for val in sparse.values)
                ):
                    raise ValidationError(f"Invalid sparse vector for chunk {chunk.chunk_id}")
                records.append(
                    IndexRecord(
                        chunk_id=chunk.chunk_id,
                        point_id=chunk.point_id,
                        payload=chunk.payload,
                        dense=dense,
                        sparse=sparse,
                    )
                )
            self._writer.write_batch(records)
            indexed_total += len(records)
        return indexed_total
