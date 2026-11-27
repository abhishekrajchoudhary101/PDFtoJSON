"""JSON Schema validation for extracted document payloads."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from src.schema import DEFAULT_SCHEMA_PATH, load_schema


class SchemaValidationError(ValueError):
    """Raised when an extracted document fails JSON Schema validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        summary = "; ".join(errors[:5])
        if len(errors) > 5:
            summary += f" (and {len(errors) - 5} more)"
        super().__init__(f"Output JSON failed schema validation: {summary}")


@lru_cache(maxsize=4)
def _get_validator(schema_path_str: str) -> Draft202012Validator:
    """Compile and cache a Draft 2020-12 validator for the target schema path."""
    schema = load_schema(Path(schema_path_str))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_document(
    document: dict[str, Any],
    schema_path: Path | None = None,
) -> list[str]:
    """Validate a document dict against output_schema.json and return error messages."""
    resolved = str((schema_path or DEFAULT_SCHEMA_PATH).resolve())
    validator = _get_validator(resolved)
    errors = sorted(validator.iter_errors(document), key=lambda err: list(err.path))
    formatted: list[str] = []
    for err in errors:
        location = ".".join(str(part) for part in err.path) or "<root>"
        formatted.append(f"{location}: {err.message}")
    return formatted


def assert_valid_document(
    document: dict[str, Any],
    schema_path: Path | None = None,
) -> None:
    """Validate document against output_schema.json or raise SchemaValidationError."""
    errors = validate_document(document, schema_path=schema_path)
    if errors:
        raise SchemaValidationError(errors)
