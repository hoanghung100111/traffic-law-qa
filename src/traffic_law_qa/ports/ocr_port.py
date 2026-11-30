"""Abstract port contracts loading document pages or transcribing via OCR."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class DocumentPage:
    """Base64-encoded rasterized document page ready for VLM OCR transcription."""

    page_number: int
    mime_type: str
    data_base64: str


class DocumentPageLoaderPort(Protocol):
    """Validates file signatures before extracting ordered DocumentPages."""

    def load_pages(self, path: Path) -> list[DocumentPage]: ...


class DocumentOcrPort(Protocol):
    """Transcribes ordered document pages into structured legal Markdown."""

    def extract_markdown(self, pages: Sequence[DocumentPage]) -> str: ...
