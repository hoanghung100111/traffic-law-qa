"""Pure domain DataOps auditor enforcing TFDV-style schema, skew, reference invariants."""

from collections.abc import Sequence
from dataclasses import dataclass

from traffic_law_qa.domain.corpus_normalizer import CorpusNormalizer
from traffic_law_qa.domain.entities import CorpusChunk
from traffic_law_qa.domain.exceptions import ValidationError


@dataclass(frozen=True)
class DataOpsBounds:
    """Configurable DataOps distribution plus referential integrity thresholds."""

    min_law_chunks: int = 400
    min_decree_chunks: int = 300
    min_decree_fine_coverage_ratio: float = 0.40
    max_unresolved_reference_ratio: float = 0.05
    min_chunk_chars: int = 20
    max_chunk_chars: int = 12000


@dataclass(frozen=True)
class DataQualityReport:
    """Structured DataOps validation report across statute plus decree provisions."""

    passed: bool
    total_chunks: int
    law_chunks: int
    decree_chunks: int
    decree_fine_coverage_ratio: float
    total_references: int
    unresolved_references: int
    unresolved_reference_ratio: float
    length_anomalies: int
    violations: tuple[str, ...]


class DataQualityAuditor:
    """Audits legal corpus slices for distribution skew, dangling citations, anomalies."""

    def __init__(self, bounds: DataOpsBounds) -> None:
        self._bounds = bounds

    def audit(self, chunks: Sequence[CorpusChunk]) -> DataQualityReport:
        """Evaluate corpus health returning a full DataQualityReport."""
        CorpusNormalizer.validate_chunks(chunks)
        known_ids = {c.chunk_id for c in chunks}
        law_count = 0
        decree_count = 0
        decree_with_fine = 0
        total_refs = 0
        unresolved_refs = 0
        length_anomalies = 0

        for chunk in chunks:
            char_len = len(chunk.text.strip())
            if not self._bounds.min_chunk_chars <= char_len <= self._bounds.max_chunk_chars:
                length_anomalies += 1

            doc_type = str(chunk.payload.get("loai_van_ban", ""))
            if doc_type == "luat":
                law_count += 1
            elif doc_type == "nghi_dinh":
                decree_count += 1
                if chunk.payload.get("muc_phat_tu") is not None:
                    decree_with_fine += 1

            raw_refs = chunk.payload.get("referenced_dieu") or ()
            for ref in raw_refs:
                if isinstance(ref, str):
                    total_refs += 1
                    if ref not in known_ids and f"{ref}_p1" not in known_ids:
                        unresolved_refs += 1

        fine_ratio = (decree_with_fine / decree_count) if decree_count > 0 else 0.0
        unresolved_ratio = (unresolved_refs / total_refs) if total_refs > 0 else 0.0

        violations: list[str] = []
        if law_count < self._bounds.min_law_chunks:
            violations.append(f"Law chunks {law_count} < {self._bounds.min_law_chunks}")
        if decree_count < self._bounds.min_decree_chunks:
            violations.append(f"Decree chunks {decree_count} < {self._bounds.min_decree_chunks}")
        if fine_ratio < self._bounds.min_decree_fine_coverage_ratio:
            min_fine = self._bounds.min_decree_fine_coverage_ratio
            violations.append(f"Decree fine coverage {fine_ratio:.3f} < {min_fine}")
        if unresolved_ratio > self._bounds.max_unresolved_reference_ratio:
            violations.append(
                f"Unresolved reference ratio {unresolved_ratio:.3f} > "
                f"{self._bounds.max_unresolved_reference_ratio}"
            )
        if length_anomalies > 0:
            violations.append(f"Chunk length anomalies detected: {length_anomalies}")

        return DataQualityReport(
            passed=len(violations) == 0,
            total_chunks=len(chunks),
            law_chunks=law_count,
            decree_chunks=decree_count,
            decree_fine_coverage_ratio=round(fine_ratio, 4),
            total_references=total_refs,
            unresolved_references=unresolved_refs,
            unresolved_reference_ratio=round(unresolved_ratio, 4),
            length_anomalies=length_anomalies,
            violations=tuple(violations),
        )

    def enforce(self, chunks: Sequence[CorpusChunk]) -> DataQualityReport:
        """Run corpus audit raising ValidationError if any DataOps invariant fails."""
        report = self.audit(chunks)
        if not report.passed:
            raise ValidationError("; ".join(report.violations))
        return report
