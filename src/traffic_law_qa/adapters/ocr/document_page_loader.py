"""Secure PDF or image page loader verifying magic bytes before rasterization."""

import base64
import io
from pathlib import Path

import pypdfium2 as pdfium

from traffic_law_qa.domain.exceptions import ValidationError
from traffic_law_qa.ports.ocr_port import DocumentPage

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_PDF_MAGIC = b"%PDF-"


class DocumentPageLoaderAdapter:
    """Loads validated PDF or image files into base64-encoded DocumentPages."""

    def __init__(self, max_file_bytes: int = 20971520, pdf_render_scale: float = 2.0) -> None:
        self._max_bytes = max_file_bytes
        self._pdf_scale = pdf_render_scale

    def load_pages(self, path: Path) -> list[DocumentPage]:
        """Verify file size plus magic-byte header before extracting pages."""
        resolved = path.resolve()
        if not resolved.is_file():
            raise ValidationError(f"Input document not found: {path}")
        size = resolved.stat().st_size
        if size == 0 or size > self._max_bytes:
            raise ValidationError("Document is empty or exceeds maximum file size ceiling")

        raw = resolved.read_bytes()
        if raw.startswith(_PDF_MAGIC):
            return self._render_pdf(raw)
        mime = self._detect_image_mime(raw)
        encoded = base64.b64encode(raw).decode("ascii")
        return [DocumentPage(page_number=1, mime_type=mime, data_base64=encoded)]

    def _render_pdf(self, raw_pdf: bytes) -> list[DocumentPage]:
        doc = pdfium.PdfDocument(raw_pdf)
        try:
            total = len(doc)
            if total == 0:
                raise ValidationError("PDF contains zero pages")
            pages: list[DocumentPage] = []
            for idx in range(total):
                page = doc[idx]
                bitmap = page.render(scale=self._pdf_scale)
                pil_image = bitmap.to_pil()
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG")
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
                pages.append(
                    DocumentPage(
                        page_number=idx + 1,
                        mime_type="image/png",
                        data_base64=encoded,
                    )
                )
            return pages
        finally:
            doc.close()

    @staticmethod
    def _detect_image_mime(raw: bytes) -> str:
        if raw.startswith(_PNG_MAGIC):
            return "image/png"
        if raw.startswith(_JPEG_MAGIC):
            return "image/jpeg"
        if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            return "image/webp"
        raise ValidationError("Unsupported file signature; expected PDF, PNG, JPEG, or WEBP")
