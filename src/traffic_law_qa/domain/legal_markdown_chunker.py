"""Pure domain chunker parsing Baidu Unlimited-OCR Markdown into CorpusChunks."""

import re
from typing import Any, Literal

from traffic_law_qa.domain.corpus_normalizer import CorpusNormalizer
from traffic_law_qa.domain.entities import CorpusChunk
from traffic_law_qa.domain.exceptions import ValidationError

_CHUONG_HEADER = re.compile(r"^#{1,3}\s*Chương\s+([IVXLCDM\d]+)[.:\s-]*(.*)$", re.IGNORECASE)
_MUC_HEADER = re.compile(r"^#{1,4}\s*Mục\s+(\d+)[.:\s-]*(.*)$", re.IGNORECASE)
_DIEU_HEADER = re.compile(r"^#{1,4}\s*Điều\s+(\d{1,3})[.:\s-]*(.*)$", re.IGNORECASE)
_KHOAN_START = re.compile(r"^(?:\*\*|__)?(\d{1,2})\.(?:\*\*|__)?\s+(.*)$")
_FINE_RANGE = re.compile(
    r"phạt\s+tiền\s+từ\s+([\d.,]+)\s*đồng\s+đến\s+([\d.,]+)\s*đồng",
    re.IGNORECASE,
)
_SAME_DIEU_REF = re.compile(r"khoản\s+(\d{1,2})\s+Điều\s+này", re.IGNORECASE)
_CROSS_DIEU_REF = re.compile(r"khoản\s+(\d{1,2})\s+Điều\s+(\d{1,3})", re.IGNORECASE)


class LegalMarkdownChunker:
    """Splits structured Vietnamese legal Markdown into provision-level CorpusChunks."""

    @classmethod
    def chunk_markdown(
        cls,
        markdown: str,
        so_hieu: str,
        ten_van_ban: str,
        loai_van_ban: Literal["nghi_dinh", "luat"],
    ) -> list[CorpusChunk]:
        """Parse hierarchical headings, clauses, fine ranges, cross-references."""
        if not markdown.strip():
            raise ValidationError("OCR Markdown output is empty")

        chuong_so: str | None = None
        muc_so: str | None = None
        current_dieu: int | None = None
        current_dieu_ten = ""
        current_khoan: int | None = None
        buffer: list[str] = []
        chunks: list[CorpusChunk] = []

        def flush_current() -> None:
            nonlocal buffer
            if current_dieu is None or not buffer:
                buffer = []
                return
            body = "\n".join(buffer).strip()
            buffer = []
            if not body:
                return
            chunks.append(
                cls._build_chunk(
                    body=body,
                    so_hieu=so_hieu,
                    ten_van_ban=ten_van_ban,
                    loai_van_ban=loai_van_ban,
                    chuong_so=chuong_so,
                    muc_so=muc_so,
                    dieu_so=current_dieu,
                    dieu_ten=current_dieu_ten,
                    khoan_so=current_khoan,
                )
            )

        for raw_line in markdown.splitlines():
            line = raw_line.strip()
            if not line:
                if buffer:
                    buffer.append("")
                continue

            ch_match = _CHUONG_HEADER.match(line)
            if ch_match:
                flush_current()
                chuong_so = ch_match.group(1)
                current_dieu = None
                current_khoan = None
                continue

            muc_match = _MUC_HEADER.match(line)
            if muc_match:
                flush_current()
                muc_so = muc_match.group(1)
                continue

            dieu_match = _DIEU_HEADER.match(line)
            if dieu_match:
                flush_current()
                current_dieu = int(dieu_match.group(1))
                current_dieu_ten = f"Điều {current_dieu}. {dieu_match.group(2).strip()}".strip(". ")
                current_khoan = None
                continue

            khoan_match = _KHOAN_START.match(line)
            if khoan_match and current_dieu is not None:
                flush_current()
                current_khoan = int(khoan_match.group(1))
                buffer.append(line)
                continue

            if current_dieu is not None:
                buffer.append(line)

        flush_current()
        CorpusNormalizer.validate_chunks(chunks)
        return chunks

    @classmethod
    def _build_chunk(
        cls,
        *,
        body: str,
        so_hieu: str,
        ten_van_ban: str,
        loai_van_ban: Literal["nghi_dinh", "luat"],
        chuong_so: str | None,
        muc_so: str | None,
        dieu_so: int,
        dieu_ten: str,
        khoan_so: int | None,
    ) -> CorpusChunk:
        if loai_van_ban == "nghi_dinh":
            chunk_id = f"dieu_{dieu_so}_khoan_{khoan_so or 0}"
        else:
            ch_tag = f"_c{chuong_so}" if chuong_so else ""
            kh_tag = f"_k{khoan_so}" if khoan_so else ""
            chunk_id = f"{so_hieu}{ch_tag}_d{dieu_so}{kh_tag}"

        khoan_label = f" > Khoản {khoan_so}" if khoan_so else ""
        ch_label = f" > Chương {chuong_so}" if chuong_so else ""
        context_header = f"[Ngữ cảnh: {so_hieu}{ch_label} > {dieu_ten}{khoan_label}]"
        full_text = f"{context_header}\n\n[{dieu_ten}]\n{body}"

        phat_tu, phat_den = cls._extract_fine_range(body)
        refs = cls._extract_references(body, dieu_so, loai_van_ban)

        payload: dict[str, Any] = {
            "chunk_id": chunk_id,
            "chunk_level": "khoan" if khoan_so else "dieu",
            "loai_van_ban": loai_van_ban,
            "so_hieu": so_hieu,
            "ten_luat": ten_van_ban,
            "chuong_so": chuong_so,
            "chuong_ten": None,
            "muc_so": muc_so,
            "dieu_so": dieu_so,
            "dieu_ten": dieu_ten,
            "khoan_so": khoan_so,
            "diem_range": None,
            "referenced_dieu": refs,
            "parent_dieu_header": f"dieu_{dieu_so}",
            "muc_phat_tu": phat_tu,
            "muc_phat_den": phat_den,
            "text_preview": full_text[:200],
            "text": full_text,
        }
        return CorpusChunk(
            chunk_id=chunk_id,
            point_id=CorpusNormalizer.stable_point_id(chunk_id),
            text=full_text,
            payload=payload,
        )

    @staticmethod
    def _extract_fine_range(body: str) -> tuple[int | None, int | None]:
        match = _FINE_RANGE.search(body)
        if not match:
            return None, None
        lower_digits = re.sub(r"\D", "", match.group(1))
        upper_digits = re.sub(r"\D", "", match.group(2))
        if not lower_digits or not upper_digits:
            return None, None
        return int(lower_digits), int(upper_digits)

    @staticmethod
    def _extract_references(
        body: str,
        dieu_so: int,
        loai_van_ban: Literal["nghi_dinh", "luat"],
    ) -> list[str | int]:
        if loai_van_ban == "luat":
            dieu_nums = {int(m.group(2)) for m in _CROSS_DIEU_REF.finditer(body)}
            return sorted(dieu_nums)
        refs: list[str] = []
        for same_m in _SAME_DIEU_REF.finditer(body):
            refs.append(f"dieu_{dieu_so}_khoan_{int(same_m.group(1))}")
        for cross_m in _CROSS_DIEU_REF.finditer(body):
            refs.append(f"dieu_{int(cross_m.group(2))}_khoan_{int(cross_m.group(1))}")
        return list(dict.fromkeys(refs))
