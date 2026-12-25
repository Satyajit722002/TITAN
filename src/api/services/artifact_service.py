"""Secure opaque-token artifact registry preventing path traversal and secret leaks."""
from __future__ import annotations

import base64
import hashlib
import hmac
import mimetypes
from pathlib import Path

from src.api.exceptions import ForbiddenError, NotFoundError

DENIED_SUBSTRINGS = (".env", "backups", "checkpoints", ".git", ".sqlite", ".pt", ".pth")


class ArtifactService:
    """Issue and resolve HMAC-signed opaque artifact identifiers within allowlisted roots."""

    def __init__(self, *, allowed_roots: tuple[Path, ...], signing_secret: str) -> None:
        self.allowed_roots = tuple(root.resolve() for root in allowed_roots)
        self._key = signing_secret.encode("utf-8")

    def _sign(self, payload: str) -> str:
        return hmac.new(self._key, payload.encode("utf-8"), hashlib.sha256).hexdigest()[:24]

    def _validate_path(self, target: Path) -> Path:
        raw_str = str(target)
        if "\x00" in raw_str:
            raise ForbiddenError("Invalid artifact path.")
        resolved = target.resolve()
        # Block symlinks/junctions escaping allowlisted roots
        if not any(resolved == root or root in resolved.parents for root in self.allowed_roots):
            raise ForbiddenError("Artifact path is outside allowlisted roots.")
        lowered = str(resolved).lower()
        for denied in DENIED_SUBSTRINGS:
            if denied in lowered:
                raise ForbiddenError("Access to this file type or directory is prohibited.")
        return resolved

    def register(self, path: Path | str) -> str:
        """Return an opaque HMAC-signed token for an existing allowlisted artifact file."""
        resolved = self._validate_path(Path(path))
        encoded = base64.urlsafe_b64encode(str(resolved).encode("utf-8")).decode("ascii").rstrip("=")
        sig = self._sign(encoded)
        return f"{encoded}.{sig}"

    def resolve(self, artifact_id: str) -> tuple[Path, str]:
        """Verify token signature, allowlist root, and return ``(resolved_path, media_type)``."""
        if not artifact_id or "." not in artifact_id or len(artifact_id) > 2048:
            raise NotFoundError("Invalid artifact identifier.")
        encoded, sig = artifact_id.rsplit(".", 1)
        expected = self._sign(encoded)
        if not hmac.compare_digest(sig, expected):
            raise ForbiddenError("Invalid or tampered artifact identifier.")
        try:
            padded = encoded + "=" * (-len(encoded) % 4)
            raw_path = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        except Exception as exc:
            raise NotFoundError("Malformed artifact identifier.") from exc

        resolved = self._validate_path(Path(raw_path))
        if not resolved.exists() or not resolved.is_file():
            raise NotFoundError("Artifact file not found.")
        media_type, _ = mimetypes.guess_type(str(resolved))
        return resolved, media_type or "application/octet-stream"
