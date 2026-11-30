"""Pure domain normalizer enforcing corpus schema integrity before indexing."""

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from traffic_law_qa.domain.entities import CorpusChunk
from traffic_law_qa.domain.exceptions import ValidationError


class CorpusNormalizer:
    """Normalizes statute or decree JSON records into collision-checked CorpusChunks."""

    @staticmethod
    def stable_point_id(chunk_id: str) -> int:
        """Compute deterministic 63-bit integer ID unaffected by hash randomization."""
        return int(hashlib.md5(chunk_id.encode("utf-8")).hexdigest(), 16) % (2**63)

    @staticmethod
    def sanitize_ocr_text(text: str, replacements: Mapping[str, str] | None = None) -> str:
        """Repair systematic OCR corruption patterns inside legal provision text."""
        import unicodedata

        cleaned = unicodedata.normalize("NFC", text)
        if not replacements:
            return cleaned
        for corrupted, canonical in replacements.items():
            if corrupted in cleaned:
                cleaned = cleaned.replace(corrupted, canonical)
        return cleaned

    @classmethod
    def normalize_law_record(cls, raw: Mapping[str, Any]) -> CorpusChunk:
        """Transform a raw statute record into a normalized CorpusChunk."""
        try:
            meta = raw["metadata"]
            chunk_id = str(raw["chunk_id"])
            text = str(raw["text_with_context"])
            raw_text = str(raw["text"])
            payload: dict[str, Any] = {
                "chunk_id": chunk_id,
                "chunk_level": raw["chunk_level"],
                "loai_van_ban": "luat",
                "so_hieu": meta["so_luat"],
                "ten_luat": meta["ten_luat"],
                "chuong_so": meta.get("chuong_so"),
                "chuong_ten": meta.get("chuong_ten"),
                "muc_so": meta.get("muc_so"),
                "dieu_so": meta.get("dieu_so"),
                "dieu_ten": meta.get("dieu_ten"),
                "khoan_so": meta.get("khoan_so"),
                "diem_range": meta.get("diem_range"),
                "referenced_dieu": meta.get("referenced_dieu", []),
                "parent_dieu_header": meta.get("parent_dieu_header"),
                "muc_phat_tu": None,
                "muc_phat_den": None,
                "text_preview": raw_text[:200],
                "text": text,
            }
        except (KeyError, TypeError) as exc:
            raise ValidationError("Malformed statute corpus record") from exc
        return CorpusChunk(
            chunk_id=chunk_id,
            point_id=cls.stable_point_id(chunk_id),
            text=text,
            payload=payload,
        )

    @classmethod
    def normalize_decree_record(cls, raw: Mapping[str, Any]) -> CorpusChunk:
        """Transform a raw decree record into a normalized CorpusChunk."""
        try:
            meta = raw["metadata"]
            chunk_id = str(raw["id"])
            text = str(raw["page_content"])
            payload: dict[str, Any] = {
                "chunk_id": chunk_id,
                "chunk_level": "khoan" if meta.get("so_khoan") else "dieu",
                "loai_van_ban": meta["loai_van_ban"],
                "so_hieu": meta["so_hieu"],
                "ten_luat": "NGHỊ ĐỊNH 168/2024/NĐ-CP",
                "chuong_so": meta.get("chuong"),
                "chuong_ten": None,
                "muc_so": meta.get("muc") or None,
                "dieu_so": meta.get("so_dieu"),
                "dieu_ten": meta.get("ten_dieu"),
                "khoan_so": meta.get("so_khoan"),
                "diem_range": None,
                "referenced_dieu": meta.get("refs_expanded", []),
                "parent_dieu_header": meta.get("parent_id"),
                "muc_phat_tu": meta.get("muc_phat_tu"),
                "muc_phat_den": meta.get("muc_phat_den"),
                "text_preview": text[:200],
                "text": text,
            }
        except (KeyError, TypeError) as exc:
            raise ValidationError("Malformed decree corpus record") from exc
        return CorpusChunk(
            chunk_id=chunk_id,
            point_id=cls.stable_point_id(chunk_id),
            text=text,
            payload=payload,
        )

    @staticmethod
    def validate_chunks(chunks: Sequence[CorpusChunk]) -> None:
        """Ensure non-empty corpus with unique chunk IDs, texts, point IDs."""
        if not chunks:
            raise ValidationError("Corpus contains zero chunks")
        seen_ids: set[str] = set()
        seen_points: dict[int, str] = {}
        for chunk in chunks:
            if not chunk.chunk_id.strip() or not chunk.text.strip():
                raise ValidationError("Chunk ID or text cannot be blank")
            if chunk.payload.get("chunk_id") != chunk.chunk_id:
                raise ValidationError("Chunk payload ID mismatch")
            if chunk.chunk_id in seen_ids:
                raise ValidationError(f"Duplicate chunk ID: {chunk.chunk_id}")
            seen_ids.add(chunk.chunk_id)
            if chunk.point_id in seen_points:
                other = seen_points[chunk.point_id]
                raise ValidationError(f"Point ID collision between {other} vs {chunk.chunk_id}")
            seen_points[chunk.point_id] = chunk.chunk_id
