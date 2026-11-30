"""Unit tests for LegalMarkdownChunker, BaiduUnlimitedOcrAdapter, magic-byte file loader."""

import io
import json
from pathlib import Path

import httpx
import pypdfium2 as pdfium
import pytest
from PIL import Image

from traffic_law_qa.adapters.ocr.baidu_unlimited_ocr_adapter import BaiduUnlimitedOcrAdapter
from traffic_law_qa.adapters.ocr.document_page_loader import DocumentPageLoaderAdapter
from traffic_law_qa.application.ingest_legal_document import IngestLegalDocumentUseCase
from traffic_law_qa.domain.exceptions import DependencyUnavailableError, ValidationError
from traffic_law_qa.domain.legal_markdown_chunker import LegalMarkdownChunker
from traffic_law_qa.ports.ocr_port import DocumentPage


def test_legal_markdown_chunker_extracts_articles_clauses_fines_and_refs() -> None:
    markdown = (
        "## Chương II. HÀNH VI VI PHẠM, HÌNH THỨC, MỨC XỬ PHẠT\n\n"
        "### Điều 7. Xử phạt người điều khiển xe mô tô, xe gắn máy\n\n"
        "**7.** Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với hành vi:\n"
        "- **a)** Không chấp hành hiệu lệnh của đèn tín hiệu giao thông;\n\n"
        "**13.** Ngoài việc bị áp dụng hình thức xử phạt, thực hiện hành vi tại "
        "điểm a khoản 7 Điều này bị trừ điểm giấy phép lái xe 04 điểm.\n"
    )
    chunks = LegalMarkdownChunker.chunk_markdown(
        markdown=markdown,
        so_hieu="168/2024/NĐ-CP",
        ten_van_ban="NGHỊ ĐỊNH 168/2024/NĐ-CP",
        loai_van_ban="nghi_dinh",
    )
    assert len(chunks) == 2
    c7 = chunks[0]
    assert c7.chunk_id == "dieu_7_khoan_7"
    assert c7.payload["dieu_so"] == 7
    assert c7.payload["khoan_so"] == 7
    assert c7.payload["muc_phat_tu"] == 4000000
    assert c7.payload["muc_phat_den"] == 6000000

    c13 = chunks[1]
    assert c13.chunk_id == "dieu_7_khoan_13"
    assert "dieu_7_khoan_7" in c13.payload["referenced_dieu"]


def test_baidu_unlimited_ocr_adapter_sends_multimodal_qianfan_payload() -> None:
    captured_requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer bce-v3/test-key"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "### Điều 1. Phạm vi điều chỉnh\n"
                                "**1.** Nội dung khoản 1 dài hơn hai mươi ký tự."
                            )
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = BaiduUnlimitedOcrAdapter(
            client=client,
            endpoint_url="https://qianfan.baidubce.com/v2/chat/completions",
            model="unlimited-ocr-2",
            prompt="Extract Markdown",
            api_key="bce-v3/test-key",
            timeout_seconds=30.0,
            max_output_tokens=4096,
            temperature=0.0,
            max_pages_per_batch=2,
        )
        pages = [
            DocumentPage(page_number=1, mime_type="image/png", data_base64="AAAA"),
            DocumentPage(page_number=2, mime_type="image/png", data_base64="BBBB"),
            DocumentPage(page_number=3, mime_type="image/png", data_base64="CCCC"),
        ]
        md = adapter.extract_markdown(pages)
        assert "Điều 1" in md
        assert len(captured_requests) == 2
        assert captured_requests[0]["model"] == "unlimited-ocr-2"

    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))) as bad_client:
        broken = BaiduUnlimitedOcrAdapter(
            client=bad_client,
            endpoint_url="https://qianfan.baidubce.com/v2/chat/completions",
            model="unlimited-ocr-2",
            prompt="Extract",
        )
        with pytest.raises(DependencyUnavailableError):
            broken.extract_markdown(pages[:1])


def test_document_page_loader_enforces_magic_bytes_and_renders_pdf(tmp_path: Path) -> None:
    loader = DocumentPageLoaderAdapter(max_file_bytes=1024 * 1024, pdf_render_scale=1.5)

    spoofed = tmp_path / "malicious.png"
    spoofed.write_bytes(b"<!DOCTYPE html><script>alert(1)</script>")
    with pytest.raises(ValidationError):
        loader.load_pages(spoofed)

    png_path = tmp_path / "page1.png"
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_path.write_bytes(buf.getvalue())
    img_pages = loader.load_pages(png_path)
    assert len(img_pages) == 1 and img_pages[0].mime_type == "image/png"

    pdf_path = tmp_path / "scan.pdf"
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    pdf.save(pdf_path)
    pdf.close()
    pdf_pages = loader.load_pages(pdf_path)
    assert len(pdf_pages) == 1 and pdf_pages[0].mime_type == "image/png"


def test_ingest_legal_document_use_case_end_to_end(tmp_path: Path) -> None:
    png_path = tmp_path / "nd168_p1.png"
    img = Image.new("RGB", (32, 32), color=(255, 255, 255))
    img.save(png_path, format="PNG")

    class FakeBaiduOcr:
        def extract_markdown(self, pages: object) -> str:
            return (
                "## Chương II. XỬ PHẠT\n"
                "### Điều 7. Xe mô tô\n"
                "**7.** Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng khi có nồng độ còn.\n"
            )

    out_jsonl = tmp_path / "out.jsonl"
    use_case = IngestLegalDocumentUseCase(
        page_loader=DocumentPageLoaderAdapter(max_file_bytes=1024 * 1024),
        ocr_engine=FakeBaiduOcr(),  # type: ignore[arg-type]
        ocr_replacements={"nồng độ còn": "nồng độ cồn"},
    )
    chunks = use_case.ingest_to_jsonl(
        input_path=png_path,
        output_path=out_jsonl,
        so_hieu="168/2024/NĐ-CP",
        ten_van_ban="NGHỊ ĐỊNH 168/2024/NĐ-CP",
        loai_van_ban="nghi_dinh",
    )
    assert len(chunks) == 1
    assert "nồng độ cồn" in chunks[0].text
    written_lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(written_lines) == 1
