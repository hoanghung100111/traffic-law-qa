"""Pure domain analyzer parsing citations, vehicles, intents, canonical cache keys."""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_DIEU_REGEX = re.compile(r"\bđiều\s+(\d{1,3})\b", re.IGNORECASE)
_KHOAN_REGEX = re.compile(r"\bkhoản\s+(\d{1,2})\b", re.IGNORECASE)
_SO_HIEU_REGEX = re.compile(r"\b(\d{2,3}/\d{4}/(?:NĐ-CP|QH\d{2}))\b", re.IGNORECASE)
_TOKEN_SPLIT = re.compile(r"[^\w]+", re.UNICODE)


@dataclass(frozen=True)
class AnalyzedQuery:
    """Structured legal signals extracted from a natural-language user question."""

    original_query: str
    expanded_query: str
    canonical_key: str
    vehicle_type: str | None
    explicit_dieu: int | None
    explicit_khoan: int | None
    explicit_so_hieu: str | None
    asks_fine: bool
    asks_point_deduction: bool
    content_tokens: frozenset[str]


class LegalQueryAnalyzer:
    """Extracts statutory structure, expands colloquial slang, normalizes cache keys."""

    def __init__(
        self,
        colloquial_expansions: Mapping[str, str],
        vehicle_keywords: Mapping[str, Sequence[str]],
        vehicle_decree_articles: Mapping[str, Sequence[int]],
        intent_keywords: Mapping[str, Sequence[str]],
    ) -> None:
        self._expansions = sorted(
            ((k.lower(), v) for k, v in colloquial_expansions.items()),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        self._vehicles = {
            v_type: tuple(
                re.compile(rf"(?<!\w){re.escape(w.lower())}(?!\w)", re.UNICODE) for w in words
            )
            for v_type, words in vehicle_keywords.items()
        }
        self._vehicle_articles = {
            v_type: tuple(arts) for v_type, arts in vehicle_decree_articles.items()
        }
        self._fine_words = tuple(w.lower() for w in intent_keywords.get("fine", ()))
        self._point_words = tuple(w.lower() for w in intent_keywords.get("point_deduction", ()))

    def canonical_cache_key(self, query: str) -> str:
        """Normalize Unicode, casing, punctuation, whitespace for high-hit exact caching."""
        nfc = unicodedata.normalize("NFC", query).lower()
        tokens = [tok for tok in _TOKEN_SPLIT.split(nfc) if tok]
        return " ".join(tokens)

    def analyze(self, query: str) -> AnalyzedQuery:
        """Analyze a user query into expanded search text plus structural constraints."""
        nfc = unicodedata.normalize("NFC", query).strip()
        lowered = nfc.lower()

        dieu_match = _DIEU_REGEX.search(lowered)
        khoan_match = _KHOAN_REGEX.search(lowered)
        so_hieu_match = _SO_HIEU_REGEX.search(nfc)
        if so_hieu_match:
            explicit_so_hieu: str | None = so_hieu_match.group(1).upper()
        elif "nghị định 168" in lowered or "nđ 168" in lowered:
            explicit_so_hieu = "168/2024/NĐ-CP"
        else:
            explicit_so_hieu = None

        detected_vehicles = [
            v_type
            for v_type, patterns in self._vehicles.items()
            if any(pat.search(lowered) for pat in patterns)
        ]
        if "xe máy chuyên dùng" in lowered:
            vehicle_type: str | None = "xe_may_chuyen_dung"
        else:
            vehicle_type = detected_vehicles[0] if len(detected_vehicles) == 1 else None

        appended_terms: list[str] = []
        for slang, statutory in self._expansions:
            if slang in lowered and statutory.lower() not in lowered:
                appended_terms.append(statutory)
        if vehicle_type == "xe_may" and "mô tô" not in lowered:
            appended_terms.append("người điều khiển xe mô tô xe gắn máy")
        elif vehicle_type == "oto" and "người điều khiển xe ô tô" not in lowered:
            appended_terms.append("người điều khiển xe ô tô")

        expanded = f"{nfc} {' '.join(appended_terms)}".strip() if appended_terms else nfc
        asks_fine = any(word in lowered for word in self._fine_words)
        asks_points = any(word in lowered for word in self._point_words)
        raw_tokens = {tok for tok in _TOKEN_SPLIT.split(expanded.lower()) if len(tok) >= 2}

        return AnalyzedQuery(
            original_query=nfc,
            expanded_query=expanded,
            canonical_key=self.canonical_cache_key(nfc),
            vehicle_type=vehicle_type,
            explicit_dieu=int(dieu_match.group(1)) if dieu_match else None,
            explicit_khoan=int(khoan_match.group(1)) if khoan_match else None,
            explicit_so_hieu=explicit_so_hieu,
            asks_fine=asks_fine,
            asks_point_deduction=asks_points,
            content_tokens=frozenset(raw_tokens),
        )
