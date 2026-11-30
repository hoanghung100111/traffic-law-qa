"""Pure domain structural booster resolving vehicle or statutory citation ambiguity."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.domain.legal_query_analyzer import AnalyzedQuery

_WORD_SPLIT = re.compile(r"[^\w]+", re.UNICODE)


@dataclass(frozen=True)
class BoostWeights:
    """Configurable additive weights for structural legal metadata re-scoring."""

    explicit_dieu_boost: float = 0.35
    explicit_khoan_boost: float = 0.20
    vehicle_match_boost: float = 0.22
    vehicle_mismatch_penalty: float = 0.28
    fine_field_boost: float = 0.10
    lexical_overlap_weight: float = 0.18


class StructuralBooster:
    """Re-scores hybrid candidates using statutory article, vehicle, fine signals."""

    def __init__(
        self,
        vehicle_decree_articles: Mapping[str, Sequence[int]],
        weights: BoostWeights,
    ) -> None:
        self._vehicle_articles = {
            v_type: frozenset(arts) for v_type, arts in vehicle_decree_articles.items()
        }
        all_mapped: set[int] = set()
        for arts in self._vehicle_articles.values():
            all_mapped.update(arts)
        self._all_vehicle_articles = frozenset(all_mapped)
        self._weights = weights

    def rerank_by_structure(
        self,
        analyzed: AnalyzedQuery,
        chunks: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Ratio-normalize candidate scores preserving relative gaps before structural boosts."""
        if not chunks:
            return []
        raw_scores = [chunk.score for chunk in chunks]
        high = max(raw_scores)
        low = min(raw_scores)

        rescored: list[RetrievedChunk] = []
        for rank, chunk in enumerate(chunks):
            if high > 1e-9 and low >= 0.0:
                base = chunk.score / high
            elif high - low > 1e-9:
                base = 0.5 + 0.5 * ((chunk.score - low) / (high - low))
            else:
                base = 1.0 - rank * 0.02
            bonus = self._compute_bonus(analyzed, chunk)
            rescored.append(replace(chunk, score=round(base + bonus, 6)))
        return sorted(rescored, key=lambda item: item.score, reverse=True)

    def _compute_bonus(self, analyzed: AnalyzedQuery, chunk: RetrievedChunk) -> float:
        bonus = 0.0
        if analyzed.explicit_so_hieu and chunk.so_hieu.upper() == analyzed.explicit_so_hieu:
            bonus += 0.15
        if analyzed.explicit_dieu is not None and chunk.dieu_so == analyzed.explicit_dieu:
            bonus += self._weights.explicit_dieu_boost
            if analyzed.explicit_khoan is not None and chunk.khoan_so == analyzed.explicit_khoan:
                bonus += self._weights.explicit_khoan_boost

        if (
            analyzed.vehicle_type is not None
            and chunk.loai_van_ban == "nghi_dinh"
            and chunk.dieu_so in self._all_vehicle_articles
        ):
            target_articles = self._vehicle_articles.get(analyzed.vehicle_type, frozenset())
            if chunk.dieu_so in target_articles:
                bonus += self._weights.vehicle_match_boost
            else:
                bonus -= self._weights.vehicle_mismatch_penalty

        if analyzed.asks_fine and chunk.muc_phat_tu is not None:
            bonus += self._weights.fine_field_boost

        lowered_exp = analyzed.expanded_query.lower()
        if "không có giấy phép lái xe" in lowered_exp and chunk.dieu_so == 18:
            bonus += self._weights.explicit_dieu_boost

        if analyzed.content_tokens:
            body = (chunk.text or chunk.text_preview).lower()
            chunk_tokens = {tok for tok in _WORD_SPLIT.split(body) if len(tok) >= 2}
            overlap = len(analyzed.content_tokens & chunk_tokens) / len(analyzed.content_tokens)
            bonus += overlap * self._weights.lexical_overlap_weight

        return bonus
