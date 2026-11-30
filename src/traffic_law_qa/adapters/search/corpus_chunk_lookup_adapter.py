"""In-memory O(1) legal chunk lookup adapter backing cross-reference expansion."""

from collections.abc import Sequence

from traffic_law_qa.domain.entities import CorpusChunk, RetrievedChunk


class InMemoryCorpusLookupAdapter:
    """Resolves supplementary provisions by chunk_id without extra network hops."""

    def __init__(self, chunks: Sequence[CorpusChunk]) -> None:
        self._by_id: dict[str, RetrievedChunk] = {
            c.chunk_id: RetrievedChunk(
                chunk_id=c.chunk_id,
                score=0.5,
                loai_van_ban=str(c.payload.get("loai_van_ban", "")),
                so_hieu=str(c.payload.get("so_hieu", "")),
                dieu_so=c.payload.get("dieu_so"),
                dieu_ten=c.payload.get("dieu_ten"),
                khoan_so=c.payload.get("khoan_so"),
                muc_phat_tu=c.payload.get("muc_phat_tu"),
                muc_phat_den=c.payload.get("muc_phat_den"),
                referenced_dieu=tuple(c.payload.get("referenced_dieu") or ()),
                text_preview=str(c.payload.get("text_preview", "")),
                text=c.text,
            )
            for c in chunks
        }

    def get_by_chunk_ids(self, chunk_ids: Sequence[str]) -> list[RetrievedChunk]:
        """Return matching RetrievedChunks preserving requested order."""
        return [self._by_id[cid] for cid in chunk_ids if cid in self._by_id]
