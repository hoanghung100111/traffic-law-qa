"""Pure domain cross-reference graph linking fine clauses, point deductions, splits."""

import re
from collections.abc import Sequence

from traffic_law_qa.domain.entities import CorpusChunk

_INTRA_KHOAN_REF = re.compile(r"\bkhoản\s+(\d{1,2})\b", re.IGNORECASE)
_SPLIT_SUFFIX = re.compile(r"^(.+)_p\d+$")


class LegalReferenceGraph:
    """Maintains bidirectional statutory citation edges plus weighted PPR adjacency."""

    def __init__(
        self,
        forward_refs: dict[str, tuple[str, ...]],
        reverse_refs: dict[str, tuple[str, ...]],
        point_deduction_refs: dict[str, tuple[str, ...]],
        split_siblings: dict[str, tuple[str, ...]],
    ) -> None:
        self._forward = forward_refs
        self._reverse = reverse_refs
        self._point_refs = point_deduction_refs
        self._siblings = split_siblings

    @classmethod
    def from_corpus(cls, chunks: Sequence[CorpusChunk]) -> "LegalReferenceGraph":
        """Build citation adjacency tables directly from normalized CorpusChunks."""
        known_ids = {chunk.chunk_id for chunk in chunks}
        forward: dict[str, list[str]] = {}
        reverse: dict[str, list[str]] = {}
        reverse_points: dict[str, list[str]] = {}
        split_groups: dict[str, list[str]] = {}

        for chunk in chunks:
            cid = chunk.chunk_id
            split_match = _SPLIT_SUFFIX.match(cid)
            if split_match:
                prefix = split_match.group(1)
                split_groups.setdefault(prefix, []).append(cid)

            raw_refs = chunk.payload.get("referenced_dieu") or ()
            valid_refs = [
                str(ref)
                for ref in raw_refs
                if isinstance(ref, str) and ref in known_ids and ref != cid
            ]
            if valid_refs:
                dedup_refs = list(dict.fromkeys(valid_refs))
                forward[cid] = dedup_refs
                for target in dedup_refs:
                    reverse.setdefault(target, []).append(cid)

            is_supplementary = (
                chunk.payload.get("loai_van_ban") == "nghi_dinh"
                and chunk.payload.get("muc_phat_tu") is None
                and any(
                    phrase in chunk.text.lower()
                    for phrase in (
                        "trừ điểm giấy phép lái xe",
                        "xử phạt bổ sung",
                        "xử phạt bô sung",
                    )
                )
            )
            dieu_so = chunk.payload.get("dieu_so")
            if is_supplementary and isinstance(dieu_so, int):
                referenced_clauses = {
                    int(m.group(1)) for m in _INTRA_KHOAN_REF.finditer(chunk.text)
                }
                for target_ref in valid_refs:
                    reverse_points.setdefault(target_ref, []).append(cid)
                for clause_num in sorted(referenced_clauses):
                    candidate_id = f"dieu_{dieu_so}_khoan_{clause_num}"
                    if candidate_id in known_ids and candidate_id != cid:
                        reverse_points.setdefault(candidate_id, []).append(cid)

        siblings_map: dict[str, tuple[str, ...]] = {}
        for group in split_groups.values():
            if len(group) > 1:
                ordered = sorted(group)
                for cid in ordered:
                    siblings_map[cid] = tuple(other for other in ordered if other != cid)

        return cls(
            forward_refs={k: tuple(dict.fromkeys(v)) for k, v in forward.items()},
            reverse_refs={k: tuple(dict.fromkeys(v)) for k, v in reverse.items()},
            point_deduction_refs={k: tuple(dict.fromkeys(v)) for k, v in reverse_points.items()},
            split_siblings=siblings_map,
        )

    def related_chunk_ids(
        self,
        chunk_id: str,
        *,
        include_point_deduction: bool = True,
        include_split_siblings: bool = True,
        include_forward_refs: bool = False,
    ) -> tuple[str, ...]:
        """Return ordered supplementary chunk IDs linked to a primary provision."""
        linked: list[str] = []
        if include_split_siblings:
            linked.extend(self._siblings.get(chunk_id, ()))
        if include_point_deduction:
            linked.extend(self._point_refs.get(chunk_id, ()))
        if include_forward_refs:
            linked.extend(self._forward.get(chunk_id, ()))
        return tuple(dict.fromkeys(linked))

    def weighted_neighbors(
        self,
        chunk_id: str,
        *,
        include_point_deduction: bool = True,
        include_split_siblings: bool = True,
        include_forward_refs: bool = True,
    ) -> list[tuple[str, float]]:
        """Return weighted outgoing citation edges for Personalized PageRank propagation."""
        weights: dict[str, float] = {}
        if include_split_siblings:
            for sib in self._siblings.get(chunk_id, ()):
                weights[sib] = max(weights.get(sib, 0.0), 1.0)
        if include_point_deduction:
            for pt in self._point_refs.get(chunk_id, ()):
                weights[pt] = max(weights.get(pt, 0.0), 0.90)
        if include_forward_refs:
            for ref in self._forward.get(chunk_id, ()):
                weights[ref] = max(weights.get(ref, 0.0), 0.55)
            for rev in self._reverse.get(chunk_id, ()):
                weights[rev] = max(weights.get(rev, 0.0), 0.35)
        return list(weights.items())
