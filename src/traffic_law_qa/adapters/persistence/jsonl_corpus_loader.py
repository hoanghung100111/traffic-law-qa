"""JSONL legal corpus reader producing normalized chunks or SHA-256 manifests."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from traffic_law_qa.domain.corpus_normalizer import CorpusNormalizer
from traffic_law_qa.domain.entities import CorpusChunk
from traffic_law_qa.domain.exceptions import ValidationError


class JsonlCorpusLoader:
    """Streams Vietnamese traffic-law statute or decree JSONL resource files."""

    def __init__(
        self,
        law_path: Path,
        decree_path: Path,
        ocr_replacements: Mapping[str, str] | None = None,
    ) -> None:
        self._law_path = law_path
        self._decree_path = decree_path
        self._ocr_replacements = dict(ocr_replacements) if ocr_replacements else None

    def load_all(self) -> list[CorpusChunk]:
        """Read, normalize, validate all statute plus decree chunks."""
        chunks: list[CorpusChunk] = []
        seen: set[str] = set()
        sources = (
            (self._law_path, CorpusNormalizer.normalize_law_record),
            (self._decree_path, CorpusNormalizer.normalize_decree_record),
        )
        for path, normalizer in sources:
            with path.open(encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValidationError(f"Invalid JSON at {path}:{line_no}") from exc
                    chunk = normalizer(raw)
                    if self._ocr_replacements:
                        clean_text = CorpusNormalizer.sanitize_ocr_text(
                            chunk.text, self._ocr_replacements
                        )
                        if clean_text != chunk.text:
                            payload = {
                                **chunk.payload,
                                "text": clean_text,
                                "text_preview": clean_text[:200],
                            }
                            chunk = replace(chunk, text=clean_text, payload=payload)
                    if chunk.chunk_id in seen:
                        raise ValidationError(f"Duplicate chunk ID: {chunk.chunk_id}")
                    seen.add(chunk.chunk_id)
                    chunks.append(chunk)
        CorpusNormalizer.validate_chunks(chunks)
        return chunks

    def build_manifest(
        self,
        embedding_model: str,
        max_length: int,
        model_revision: str,
        config_bytes: bytes,
    ) -> dict[str, Any]:
        """Compute deterministic SHA-256 provenance manifest for corpus files."""
        return {
            "schema_version": 1,
            "files": [self._file_metadata(self._law_path), self._file_metadata(self._decree_path)],
            "embedding": {
                "model_name": embedding_model,
                "max_length": max_length,
                "model_revision": model_revision,
                "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            },
        }

    @staticmethod
    def _file_metadata(path: Path) -> dict[str, Any]:
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as handle:
            for line in handle:
                digest.update(line)
                if line.strip():
                    count += 1
        return {"name": path.name, "sha256": digest.hexdigest(), "records": count}
