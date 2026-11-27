"""Schema loading, identifiers, slugs, and canonical output builders."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "output_schema.json"

_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def load_schema(schema_path: Path | None = None) -> dict[str, Any]:
    """Load and return the output JSON Schema dictionary."""
    target = schema_path or DEFAULT_SCHEMA_PATH
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def slugify(text: str, max_length: int = 80) -> str:
    """Create a deterministic URL-safe slug for a heading string."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = _NON_SLUG_RE.sub("-", ascii_text).strip("-")
    if not slug:
        # Fallback for purely non-Latin scripts: deterministic hex suffix
        raw_bytes = unicodedata.normalize("NFC", text).strip().encode("utf-8")
        if raw_bytes:
            import hashlib

            slug = f"section-{hashlib.sha1(raw_bytes).hexdigest()[:8]}"
        else:
            slug = "section"
    if len(slug) > max_length:
        slug = slug[:max_length].rstrip("-") or "section"
    return slug


class UniqueSlugRegistry:
    """Generate unique section IDs and collision-free slugs per document."""

    def __init__(self) -> None:
        self._counter = 0
        self._slug_counts: dict[str, int] = {}

    def next_id(self) -> str:
        """Return the next sequential section identifier (s-1, s-2, ...)."""
        self._counter += 1
        return f"s-{self._counter}"

    def next_slug(self, heading: str) -> str:
        """Return a unique slug, appending -2, -3, ... for duplicate headings."""
        base = slugify(heading)
        count = self._slug_counts.get(base, 0) + 1
        self._slug_counts[base] = count
        if count == 1:
            return base
        return f"{base}-{count}"


def build_error_payload(
    error_code: str,
    message: str,
    source_file: str,
    sha256: str = "",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a structured error payload written to failed/<name>.error.json."""
    payload: dict[str, Any] = {
        "error": error_code,
        "message": message,
        "source_file": source_file,
    }
    if sha256:
        payload["sha256"] = sha256
    if details:
        payload["details"] = details
    return payload
