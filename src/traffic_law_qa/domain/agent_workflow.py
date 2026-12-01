"""Pure domain rules governing bounded query decomposition, grading, rewriting."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from traffic_law_qa.domain.entities import RetrievedChunk
from traffic_law_qa.domain.exceptions import ValidationError

_VEHICLE_SUBJECT_RE = re.compile(
    r"\b(người\s+(?:lái|điều\s+khiển)\s+xe\s+(?:máy|mô\s+tô|ô\s+tô)|"
    r"xe\s+máy\s+chuyên\s+dùng|xe\s+máy|mô\s+tô|ô\s+tô|xe\s+tải|xe\s+con|xe\s+đạp)\b",
    re.IGNORECASE | re.UNICODE,
)
_TRAILING_QUESTION_RE = re.compile(
    r"\s*(?:thì\s+)?(?:bị\s+)?(?:xử\s+phạt|phạt\s+tổng\s+cộng|phạt\s+tiền|phạt|xử\s+lý)"
    r"[^,;]*$",
    re.IGNORECASE | re.UNICODE,
)
_VUA_SPLIT_RE = re.compile(r"\bvừa\s+", re.IGNORECASE | re.UNICODE)
_CONJ_SPLIT_RE = re.compile(
    r"\s*(?:đồng\s+thời|kèm\s+theo|cộng\s+thêm|lại\s+còn|và\s+lỗi)\s*",
    re.IGNORECASE | re.UNICODE,
)


class AgentWorkflowRules:
    """Stateless domain invariants for the multi-step legal reasoning loop."""

    @staticmethod
    def split_compound_query(query: str, limit: int = 4) -> list[str] | None:
        """Deterministically split multi-violation Vietnamese queries with zero LLM calls."""
        cleaned = query.strip()
        if not cleaned or limit < 2:
            return None
        veh_match = _VEHICLE_SUBJECT_RE.search(cleaned)
        subject = veh_match.group(1).strip() if veh_match else ""
        stripped = _TRAILING_QUESTION_RE.sub("", cleaned).strip(" ?!.,;")

        parts: list[str] = []
        vua_parts = _VUA_SPLIT_RE.split(stripped)
        if len(vua_parts) >= 3:
            raw_clauses = vua_parts[1:]
            parts = [c.strip(" ,;") for c in raw_clauses if len(c.strip(" ,;")) >= 4]
        else:
            conj_parts = _CONJ_SPLIT_RE.split(stripped)
            if len(conj_parts) >= 2:
                parts = [c.strip(" ,;") for c in conj_parts if len(c.strip(" ,;")) >= 4]

        if len(parts) < 2:
            return None

        normalized: list[str] = []
        for clause in parts[:limit]:
            has_subject = bool(_VEHICLE_SUBJECT_RE.search(clause))
            enriched = f"{subject} {clause}".strip() if (subject and not has_subject) else clause
            if enriched not in normalized:
                normalized.append(enriched)
        return normalized if len(normalized) >= 2 else None

    @staticmethod
    def filter_by_score_threshold(
        chunks: Sequence[RetrievedChunk],
        min_score: float,
    ) -> list[RetrievedChunk]:
        """Filter chunks by calibrated relevance score without invoking an LLM grader."""
        return [chunk for chunk in chunks if chunk.score >= min_score]

    @staticmethod
    def active_retrievals(
        questions: Sequence[str],
        retrieved: Mapping[str, Sequence[RetrievedChunk]],
    ) -> dict[str, list[RetrievedChunk]]:
        """Filter retrieved chunk mapping down to currently active sub-questions."""
        return {question: list(retrieved.get(question, ())) for question in questions}

    @staticmethod
    def has_evidence(relevant_chunks: Mapping[str, Sequence[RetrievedChunk]]) -> bool:
        """Return True only when at least one sub-question retains a verified chunk."""
        return any(bool(chunks) for chunks in relevant_chunks.values())

    @staticmethod
    def record_rewrite(
        questions: Sequence[str],
        counts: Mapping[str, int],
        old_question: str,
        new_question: str,
    ) -> tuple[list[str], dict[str, int]]:
        """Replace a rewritten sub-question while monotonically incrementing its counter."""
        replaced = [new_question if item == old_question else item for item in questions]
        deduplicated = list(dict.fromkeys(replaced))
        updated_counts = dict(counts)
        previous = counts.get(old_question, 0)
        updated_counts[new_question] = max(updated_counts.get(new_question, 0), previous + 1)
        return deduplicated, updated_counts

    @classmethod
    def parse_grades(cls, raw_text: str, expected_count: int) -> list[bool]:
        """Parse strict JSON boolean decisions returned by the relevance grader."""
        parsed = cls._parse_json_block(raw_text)
        if not isinstance(parsed, list) or len(parsed) != expected_count:
            raise ValidationError("Grader returned an unexpected number of decisions")
        if any(type(item) is not bool for item in parsed):
            raise ValidationError("Grader decisions must be strict booleans")
        return list(parsed)

    @classmethod
    def parse_sub_questions(cls, raw_text: str, limit: int) -> list[str]:
        """Parse bounded, non-empty sub-questions from decomposer JSON output."""
        parsed = cls._parse_json_block(raw_text)
        questions = parsed.get("sub_questions") if isinstance(parsed, dict) else None
        if not isinstance(questions, list) or not questions:
            raise ValidationError("Decomposer must return a non-empty sub_questions list")
        if any(not isinstance(item, str) or not item.strip() for item in questions):
            raise ValidationError("Sub-questions must be non-empty strings")
        return list(dict.fromkeys(item.strip() for item in questions[:limit]))

    @classmethod
    def parse_batch_grades(
        cls,
        raw_text: str,
        expected_lengths: Mapping[int, int],
    ) -> dict[int, list[bool]]:
        """Parse single-pass batched JSON boolean grade map across multiple sub-questions."""
        parsed = cls._parse_json_block(raw_text)
        if not isinstance(parsed, dict):
            raise ValidationError("Batch grader output must be a JSON object")
        result: dict[int, list[bool]] = {}
        for idx, count in expected_lengths.items():
            decisions = parsed.get(str(idx))
            if not isinstance(decisions, list) or len(decisions) != count:
                raise ValidationError(f"Invalid decision count for question index {idx}")
            if any(type(val) is not bool for val in decisions):
                raise ValidationError("Batch grader values must be strict booleans")
            result[idx] = list(decisions)
        return result

    @classmethod
    def parse_batch_rewrites(
        cls,
        raw_text: str,
        expected_indices: Sequence[int],
    ) -> dict[int, str]:
        """Parse single-pass batched JSON query rewrites."""
        parsed = cls._parse_json_block(raw_text)
        if not isinstance(parsed, dict):
            raise ValidationError("Batch rewriter output must be a JSON object")
        rewritten: dict[int, str] = {}
        for idx in expected_indices:
            val = parsed.get(str(idx))
            if not isinstance(val, str) or not val.strip():
                raise ValidationError(f"Missing rewritten question for index {idx}")
            rewritten[idx] = val.strip()
        return rewritten

    @staticmethod
    def _parse_json_block(raw_text: str) -> Any:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) < 3 or not lines[-1].strip().startswith("```"):
                raise ValidationError("Malformed fenced JSON block from model")
            cleaned = "\n".join(lines[1:-1])
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValidationError("Model output is not valid JSON") from exc
