"""Opaque keyset pagination cursor encoder with optional HMAC-SHA256 signing."""

import base64
import binascii
import hashlib
import hmac
import json
import re
from datetime import datetime
from typing import Literal

from traffic_law_qa.domain.exceptions import ValidationError

SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


class CursorCodec:
    """Encode keyset cursors with endpoint scope validation and optional HMAC signature."""

    @staticmethod
    def encode(
        kind: Literal["sessions", "messages"],
        timestamp: str,
        tie_breaker: str | int,
        signing_secret: str | None = None,
    ) -> str:
        """Serialize a keyset cursor as URL-safe base64 JSON with optional HMAC tag."""
        raw = json.dumps([kind, timestamp, tie_breaker], separators=(",", ":")).encode("utf-8")
        encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        if signing_secret:
            sig = hmac.new(
                signing_secret.encode("utf-8"),
                encoded.encode("ascii"),
                hashlib.sha256,
            ).digest()[:16]
            tag = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
            return f"{encoded}.{tag}"
        return encoded

    @staticmethod
    def decode(
        cursor: str,
        expected_kind: Literal["sessions", "messages"],
        signing_secret: str | None = None,
    ) -> tuple[str, str | int]:
        """Validate cursor structure, optional HMAC signature, scope, and tie-breaker."""
        if not cursor or len(cursor) > 512:
            raise ValidationError("Invalid pagination cursor")
        payload_part = cursor
        if signing_secret:
            if "." not in cursor:
                raise ValidationError("Missing pagination cursor signature")
            payload_part, provided_tag = cursor.rsplit(".", 1)
            expected_sig = hmac.new(
                signing_secret.encode("utf-8"),
                payload_part.encode("ascii"),
                hashlib.sha256,
            ).digest()[:16]
            expected_tag = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
            if not hmac.compare_digest(provided_tag, expected_tag):
                raise ValidationError("Invalid pagination cursor signature")
        elif "." in cursor:
            raise ValidationError("Unexpected pagination cursor signature")

        padding = "=" * (-len(payload_part) % 4)
        try:
            raw = base64.urlsafe_b64decode((payload_part + padding).encode("ascii"))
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
