"""Pure domain analyzer parsing citations, vehicles, numeric brackets, cache keys."""

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_DIEU_REGEX = re.compile(r"\b(?:điều|dieu)\s+(\d{1,3})\b", re.IGNORECASE)
_KHOAN_REGEX = re.compile(r"\b(?:khoản|khoan)\s+(\d{1,2})\b", re.IGNORECASE)
_SO_HIEU_REGEX = re.compile(r"\b(\d{2,3}/\d{4}/(?:NĐ-CP|ND-CP|QH\d{2}))\b", re.IGNORECASE)
_TOKEN_SPLIT = re.compile(r"[^\w]+", re.UNICODE)

_BAC_BREATH_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:mg|miligam)\s*/\s*(?:1\s*)?(?:l|lít|lit)\b",
    re.IGNORECASE,
)
_BAC_BLOOD_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:mg|miligam)(?:\s*/\s*100\s*ml|\b)",
    re.IGNORECASE,
)
_SPEED_KMH_RE = re.compile(
    r"(?:từ\s+|quá\s+|vượt\s+|trên\s+|dưới\s+)?(\d{1,3})\s*(?:đến\s*(\d{1,3})\s*)?km\s*/\s*h",
    re.IGNORECASE,
)
_ENGINE_CC_RE = re.compile(
    r"(dưới|duoi|trên|tren|từ|tu)?\s*(\d{2,4})\s*(?:cm3|cc|phân\s*khối|phan\s*khoi)",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(201\d|202[0-9])\b")


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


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
    bac_tier: str | None = None
    speed_tier: str | None = None
    engine_cc_tier: str | None = None
    temporal_marker: str | None = None
    aggravating_flags: tuple[str, ...] = ()


class LegalQueryAnalyzer:
    """Extracts statutory structure, numeric brackets, colloquial slang, cache keys."""

    def __init__(
        self,
        colloquial_expansions: Mapping[str, str],
        vehicle_keywords: Mapping[str, Sequence[str]],
        vehicle_decree_articles: Mapping[str, Sequence[int]],
        intent_keywords: Mapping[str, Sequence[str]],
    ) -> None:
        self._expansions = sorted(
            (
                (k.lower(), _strip_diacritics(k.lower()), v)
                for k, v in colloquial_expansions.items()
            ),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        self._vehicles = {
            v_type: (
                tuple(
                    re.compile(rf"(?<!\w){re.escape(w.lower())}(?!\w)", re.UNICODE) for w in words
                ),
                tuple(
                    re.compile(rf"(?<!\w){re.escape(_strip_diacritics(w.lower()))}(?!\w)")
                    for w in words
                ),
            )
            for v_type, words in vehicle_keywords.items()
        }
        self._vehicle_articles = {
            v_type: tuple(arts) for v_type, arts in vehicle_decree_articles.items()
        }
        self._fine_words = tuple(w.lower() for w in intent_keywords.get("fine", ()))
        self._fine_ascii = tuple(_strip_diacritics(w) for w in self._fine_words)
        self._point_words = tuple(w.lower() for w in intent_keywords.get("point_deduction", ()))
        self._point_ascii = tuple(_strip_diacritics(w) for w in self._point_words)

    def canonical_cache_key(self, query: str) -> str:
        """Normalize Unicode, casing, punctuation, whitespace for high-hit exact caching."""
        nfc = unicodedata.normalize("NFC", query).lower()
        tokens = [tok for tok in _TOKEN_SPLIT.split(nfc) if tok]
        return " ".join(tokens)

    def analyze(self, query: str) -> AnalyzedQuery:
        """Analyze a user query into expanded search text plus structural constraints."""
        nfc = unicodedata.normalize("NFC", query).strip()
        lowered = nfc.lower()
        ascii_low = _strip_diacritics(lowered)
        has_non_ascii = any(ord(ch) > 127 for ch in lowered)

        dieu_match = _DIEU_REGEX.search(lowered)
        khoan_match = _KHOAN_REGEX.search(lowered)
        so_hieu_match = _SO_HIEU_REGEX.search(nfc)
        explicit_so_hieu = self._resolve_so_hieu(so_hieu_match, lowered, ascii_low)
        vehicle_type = self._detect_vehicle(lowered, ascii_low, use_ascii=not has_non_ascii)

        appended_terms: list[str] = []
        for slang, slang_ascii, statutory in self._expansions:
            matched = slang in lowered or (not has_non_ascii and slang_ascii in ascii_low)
            if matched and statutory.lower() not in lowered:
                appended_terms.append(statutory)
        if vehicle_type == "xe_may" and "mô tô" not in lowered:
            appended_terms.append("người điều khiển xe mô tô xe gắn máy")
        elif vehicle_type == "oto" and "người điều khiển xe ô tô" not in lowered:
            appended_terms.append("người điều khiển xe ô tô")

        expanded = f"{nfc} {' '.join(appended_terms)}".strip() if appended_terms else nfc
        asks_fine = any(w in lowered for w in self._fine_words) or (
            not has_non_ascii and any(w in ascii_low for w in self._fine_ascii)
        )
        asks_points = any(w in lowered for w in self._point_words) or (
            not has_non_ascii and any(w in ascii_low for w in self._point_ascii)
        )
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
            bac_tier=self._extract_bac_tier(lowered, ascii_low),
            speed_tier=self._extract_speed_tier(lowered),
            engine_cc_tier=self._extract_engine_cc_tier(lowered, ascii_low),
            temporal_marker=self._extract_temporal_marker(lowered, ascii_low),
            aggravating_flags=self._extract_aggravating_flags(lowered, ascii_low),
        )

    @staticmethod
    def _resolve_so_hieu(
        match: re.Match[str] | None,
        lowered: str,
        ascii_low: str,
    ) -> str | None:
        if match:
            return match.group(1).upper().replace("ND-CP", "NĐ-CP")
        if "nghị định 168" in lowered or "nđ 168" in lowered or "nghi dinh 168" in ascii_low:
            return "168/2024/NĐ-CP"
        if "nghị định 100" in lowered or "nđ 100" in lowered or "nghi dinh 100" in ascii_low:
            return "100/2019/NĐ-CP"
        if "nghị định 123" in lowered or "nđ 123" in lowered or "nghi dinh 123" in ascii_low:
            return "123/2021/NĐ-CP"
        return None

    def _detect_vehicle(self, lowered: str, ascii_low: str, *, use_ascii: bool) -> str | None:
        if "xe máy chuyên dùng" in lowered or (use_ascii and "xe may chuyen dung" in ascii_low):
            return "xe_may_chuyen_dung"
        detected: list[str] = []
        for v_type, (uni_pats, asc_pats) in self._vehicles.items():
            if any(pat.search(lowered) for pat in uni_pats) or (
                use_ascii and any(pat.search(ascii_low) for pat in asc_pats)
            ):
                detected.append(v_type)
        return detected[0] if len(detected) == 1 else None

    @staticmethod
    def _extract_bac_tier(lowered: str, ascii_low: str) -> str | None:
        has_alc = any(
            k in ascii_low for k in ("nong do con", "say ruou", "uong ruou", "uong bia", "miligam")
        )
        if not has_alc:
            return None
        breath = _BAC_BREATH_RE.search(lowered)
        if breath:
            val = float(breath.group(1).replace(",", "."))
            if val <= 0.25:
                return "tier_1_low"
            if val <= 0.4:
                return "tier_2_mid"
            return "tier_3_high"
        if "vượt quá 80" in lowered or "trên 80" in lowered or "vuot qua 80" in ascii_low:
            return "tier_3_high"
        if "50 đến 80" in lowered or "50mg đến 80" in lowered or "50 den 80" in ascii_low:
            return "tier_2_mid"
        if "chưa vượt quá 50" in lowered or "dưới 50" in lowered or "duoi 50" in ascii_low:
            return "tier_1_low"
        blood = _BAC_BLOOD_RE.search(lowered)
        if blood:
            bval = float(blood.group(1).replace(",", "."))
            if bval <= 50.0:
                return "tier_1_low"
            if bval <= 80.0:
                return "tier_2_mid"
            return "tier_3_high"
        return "any_alcohol"

    @staticmethod
    def _extract_speed_tier(lowered: str) -> str | None:
        match = _SPEED_KMH_RE.search(lowered)
        if not match:
            return None
        low_v = int(match.group(1))
        high_v = int(match.group(2)) if match.group(2) else low_v
        probe = (low_v + high_v) / 2.0
        if "trên 35" in lowered or "vượt quá 35" in lowered or low_v >= 35:
            return "over_35"
        if (low_v >= 20 and high_v <= 35) or 20.0 < probe <= 35.0:
            return "20_to_35"
        if (low_v >= 10 and high_v <= 20) or 10.0 <= probe <= 20.0:
            return "10_to_20"
        if probe < 10.0:
            return "under_10"
        return "over_35"

    @staticmethod
    def _extract_engine_cc_tier(lowered: str, ascii_low: str) -> str | None:
        match = _ENGINE_CC_RE.search(lowered)
        if not match:
            if "hạng a1" in lowered or "hang a1" in ascii_low:
                return "under_125cc"
            return None
        prefix = (match.group(1) or "").lower()
        cc = int(match.group(2))
        if cc <= 50 and prefix in ("dưới", "duoi", ""):
            return "under_50cc"
        if cc == 125:
            return "under_125cc" if prefix in ("dưới", "duoi") else "125cc_or_more"
        return "under_125cc" if cc < 125 else "125cc_or_more"

    @staticmethod
    def _extract_temporal_marker(lowered: str, ascii_low: str) -> str | None:
        if any(
            legacy in ascii_low
            for legacy in ("nghi dinh 100", "nd 100", "nghi dinh 123", "luat 2008", "100/2019")
        ):
            return "legacy_pre_2025"
        years = [int(y) for y in _YEAR_RE.findall(lowered)]
        if years:
            if (
                max(years) <= 2024
                and "168/2024" not in lowered
                and "36/2024" not in lowered
                and "35/2024" not in lowered
            ):
                return "legacy_pre_2025"
            if max(years) >= 2025:
                return "effective_2025"
        return None

    @staticmethod
    def _extract_aggravating_flags(lowered: str, ascii_low: str) -> tuple[str, ...]:
        flags: list[str] = []
        if "tai nạn" in lowered or "tai nan" in ascii_low:
            flags.append("accident")
        if "cao tốc" in lowered or "cao toc" in ascii_low:
            flags.append("expressway")
        if "không chấp hành hiệu lệnh" in lowered and (
            "kiểm tra" in lowered or "cảnh sát" in lowered or "csgt" in lowered
        ):
            flags.append("refuse_inspection")
        if "tái phạm" in lowered or "tai pham" in ascii_low:
            flags.append("repeat_offense")
        return tuple(flags)
