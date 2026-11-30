"""Opaque keyset pagination cursor encoder validating scope integrity."""

import base64
import binascii
import json
import re
from datetime import datetime
from typing import Literal

from traffic_law_qa.domain.exceptions import ValidationError

SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


class CursorCodec:
    """Encodes keyset pagination cursors preventing cross-endpoint cursor tampering."""

    @staticmethod
    def encode(
        kind: Literal["sessions", "messages"], timestamp: str, tie_breaker: str | int
    ) -> str:
        """Serialize a keyset cursor as URL-safe base64 JSON."""
        raw = json.dumps([kind, timestamp, tie_breaker], separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @staticmethod
    def decode(
        cursor: str, expected_kind: Literal["sessions", "messages"]
    ) -> tuple[str, str | int]:
        """Validate cursor structure, scope, timestamp format, tie-breaker type."""
        if not cursor or len(cursor) > 512:
            raise ValidationError("Invalid pagination cursor")
        padding = "=" * (-len(cursor) % 4)
        try:
            raw = base64.urlsafe_b64decode((cursor + padding).encode("ascii"))
            values = json.loads(raw.decode("utf-8"))
        except (UnicodeError, binascii.Error, json.JSONDecodeError) as exc:
            raise ValidationError("Malformed pagination cursor") from exc
        if not isinstance(values, list) or len(values) != 3 or values[0] != expected_kind:
            raise ValidationError("Pagination cursor scope mismatch")
        timestamp, tie_breaker = values[1], values[2]
        if not isinstance(timestamp, str):
            raise ValidationError("Invalid cursor timestamp")
        try:
            parsed = datetime.fromisoformat(timestamp)
        except ValueError as exc:
            raise ValidationError("Invalid ISO timestamp in cursor") from exc
        if parsed.tzinfo is None:
            raise ValidationError("Cursor timestamp must include timezone")
        if expected_kind == "sessions":
            if not isinstance(tie_breaker, str) or not SESSION_ID_PATTERN.fullmatch(tie_breaker):
                raise ValidationError("Invalid session cursor identifier")
            return timestamp, tie_breaker
        if type(tie_breaker) is not int or tie_breaker < 1:
            raise ValidationError("Invalid message cursor sequence")
        return timestamp, tie_breaker
