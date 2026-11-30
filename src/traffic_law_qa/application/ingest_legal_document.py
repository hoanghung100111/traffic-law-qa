"""Application use case orchestrating Baidu Unlimited-OCR legal corpus ingestion."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from traffic_law_qa.domain.corpus_normalizer import CorpusNormalizer
from traffic_law_qa.domain.entities import CorpusChunk
from traffic_law_qa.domain.legal_markdown_chunker import LegalMarkdownChunker
from traffic_law_qa.ports.ocr_port import DocumentOcrPort, DocumentPageLoaderPort


class IngestLegalDocumentUseCase:
    """Converts scanned PDF or image legal documents into validated JSONL chunks."""

    def __init__(
        self,
        page_loader: DocumentPageLoaderPort,
        ocr_engine: DocumentOcrPort,
        ocr_replacements: Mapping[str, str] | None = None,
    ) -> None:
        self._loader = page_loader
        self._ocr = ocr_engine
        self._replacements = dict(ocr_replacements) if ocr_replacements else None

    def ingest_to_jsonl(
        self,
        *,
        input_path: Path,
        output_path: Path,
        so_hieu: str,
        ten_van_ban: str,
        loai_van_ban: Literal["nghi_dinh", "luat"],
    ) -> list[CorpusChunk]:
        """Load pages, transcribe via Baidu Unlimited-OCR, sanitize, chunk, save JSONL."""
        pages = self._loader.load_pages(input_path)
        raw_markdown = self._ocr.extract_markdown(pages)
        clean_markdown = CorpusNormalizer.sanitize_ocr_text(raw_markdown, self._replacements)
        chunks = LegalMarkdownChunker.chunk_markdown(
            markdown=clean_markdown,
            so_hieu=so_hieu,
            ten_van_ban=ten_van_ban,
            loai_van_ban=loai_van_ban,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [self._to_jsonl_line(chunk, loai_van_ban) for chunk in chunks]
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return chunks

    @staticmethod
    def _to_jsonl_line(
        chunk: CorpusChunk,
        loai_van_ban: Literal["nghi_dinh", "luat"],
    ) -> str:
        p = chunk.payload
        if loai_van_ban == "nghi_dinh":
            record = {
                "id": chunk.chunk_id,
                "page_content": chunk.text,
                "metadata": {
                    "so_dieu": p["dieu_so"],
                    "ten_dieu": p["dieu_ten"],
                    "so_khoan": p["khoan_so"],
                    "chuong": p["chuong_so"],
                    "muc": p["muc_so"],
                    "parent_id": p["parent_dieu_header"],
                    "muc_phat_tu": p["muc_phat_tu"],
                    "muc_phat_den": p["muc_phat_den"],
                    "refs_expanded": p["referenced_dieu"],
                    "loai_van_ban": "nghi_dinh",
                    "so_hieu": p["so_hieu"],
                },
            }
        else:
            record = {
                "chunk_id": chunk.chunk_id,
                "chunk_level": p["chunk_level"],
                "text": chunk.text,
                "text_with_context": chunk.text,
                "metadata": {
                    "so_luat": p["so_hieu"],
                    "ten_luat": p["ten_luat"],
                    "chuong_so": p["chuong_so"],
                    "muc_so": p["muc_so"],
                    "dieu_so": p["dieu_so"],
                    "dieu_ten": p["dieu_ten"],
                    "khoan_so": p["khoan_so"],
                    "referenced_dieu": p["referenced_dieu"],
                    "parent_dieu_header": p["parent_dieu_header"],
                },
            }
        return json.dumps(record, ensure_ascii=False)
