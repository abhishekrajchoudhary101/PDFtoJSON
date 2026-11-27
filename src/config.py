"""Configuration loading, validation, and CLI override handling."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when configuration or CLI parameter values are invalid."""


@dataclass
class PathsConfig:
    """Directory paths used by the batch pipeline."""

    input_dir: str = "input"
    output_dir: str = "output"
    processed_dir: str = "processed"
    failed_dir: str = "failed"
    logs_dir: str = "logs"
    cache_dir: str = "cache"


@dataclass
class ProcessingConfig:
    """Runtime execution, batch, and output toggles."""

    workers: int = 1
    timeout_seconds: int = 120
    move_processed: bool = False
    move_failed: bool = True
    skip_existing: bool = False
    force: bool = False
    watch_interval_seconds: float = 2.0
    formats: list[str] = field(default_factory=lambda: ["json"])
    extract_images: bool = True
    extract_tables_csv: bool = False
    flat: bool = False
    no_content: bool = False
    max_depth: int = 3


@dataclass
class LoggingConfig:
    """Rotating log configuration."""

    level: str = "INFO"
    max_bytes: int = 5 * 1024 * 1024
    backup_count: int = 3


@dataclass
class CleaningConfig:
    """Text normalization and cross-page boilerplate removal settings."""

    repeated_header_footer_min_ratio: float = 0.50
    header_zone_ratio: float = 0.12
    footer_zone_ratio: float = 0.12
    strip_page_numbers: bool = True
    strip_watermarks: bool = True
    strip_disclaimers: bool = True
    disclaimer_min_ratio: float = 0.40
    watermark_min_ratio: float = 0.50
    dehyphenate: bool = True
    normalize_unicode: bool = True
    fix_ligatures: bool = True


@dataclass
class HeadingWeightsConfig:
    """Weights and penalties for heuristic heading confidence scoring."""

    font_size: float = 0.35
    bold: float = 0.22
    numbering: float = 0.22
    all_caps: float = 0.10
    short_length: float = 0.08
    no_trailing_period: float = 0.07
    vertical_gap: float = 0.10
    centered: float = 0.06
    font_change: float = 0.08
    color_change: float = 0.05


@dataclass
class HeadingPenaltiesConfig:
    """Penalties deducted from candidate heading confidence."""

    trailing_period: float = 0.20
    too_long: float = 0.35
    italic_only_body_size: float = 0.10


@dataclass
class HeadingConfig:
    """Heading extraction thresholds and behavior."""

    prefer_bookmarks: bool = True
    confidence_threshold: float = 0.55
    size_cluster_tolerance: float = 0.6
    max_heading_words: int = 18
    max_heading_chars: int = 180
    merge_consecutive_lines: bool = True
    merge_line_gap_ratio: float = 1.5
    center_tolerance_ratio: float = 0.15
    vertical_gap_multiplier: float = 1.35
    min_all_caps_alpha_chars: int = 4
    numbering_overrides_size: bool = True
    weights: HeadingWeightsConfig = field(default_factory=HeadingWeightsConfig)
    penalties: HeadingPenaltiesConfig = field(default_factory=HeadingPenaltiesConfig)


@dataclass
class HierarchyConfig:
    """Tree construction rules for H1-H6 sections."""

    fix_level_jumps: bool = True
    create_preamble: bool = True
    preamble_title: str = "Preamble"


@dataclass
class ContentConfig:
    """Thresholds for column ordering, tables, code, quotes, footnotes, and images."""

    detect_columns: bool = True
    column_gap_min_pt: float = 18.0
    column_gutter_tolerance: float = 0.05
    quote_indent_min_pt: float = 18.0
    footnote_max_size_ratio: float = 0.88
    footnote_bottom_zone_ratio: float = 0.22
    code_font_keywords: list[str] = field(
        default_factory=lambda: [
            "courier",
            "consolas",
            "monaco",
            "menlo",
            "mono",
            "code",
            "inconsolata",
            "fixed",
            "typewriter",
            "dejavu sans mono",
            "liberation mono",
        ]
    )
    table_fallback_pdfplumber: bool = True
    table_min_rows: int = 2
    table_min_cols: int = 2
    image_min_width: int = 16
    image_min_height: int = 16


@dataclass
class AppConfig:
    """Complete application configuration."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    heading: HeadingConfig = field(default_factory=HeadingConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    content: ContentConfig = field(default_factory=ContentConfig)


VALID_FORMATS = {"json", "jsonl", "md", "all"}


def normalize_formats(formats: list[str] | str) -> list[str]:
    """Expand and validate output format specifications."""
    if isinstance(formats, str):
        raw_items = [part.strip().lower() for part in formats.split(",") if part.strip()]
    else:
        raw_items = [str(part).strip().lower() for part in formats if str(part).strip()]
    if not raw_items:
        raise ConfigError("At least one output format must be specified.")
    expanded: list[str] = []
    for item in raw_items:
        if item not in VALID_FORMATS:
            raise ConfigError(f"Unsupported format '{item}'. Valid options: json, jsonl, md, all.")
        if item == "all":
            for fmt in ("json", "jsonl", "md"):
                if fmt not in expanded:
                    expanded.append(fmt)
        elif item not in expanded:
            expanded.append(item)
    return expanded


def parse_page_spec(spec: str | None) -> set[int] | None:
    """Parse a 1-indexed page filter string such as '1-10,15' into page numbers."""
    if spec is None or not str(spec).strip():
        return None
    pages: set[int] = set()
    for token in str(spec).split(","):
        part = token.strip()
        if not part:
            raise ConfigError(f"Invalid empty page range segment in '{spec}'.")
        if "-" in part:
            pieces = part.split("-", 1)
            if not pieces[0].isdigit() or not pieces[1].isdigit():
                raise ConfigError(f"Invalid page range '{part}' in '{spec}'.")
            start, end = int(pieces[0]), int(pieces[1])
            if start < 1 or end < start:
                raise ConfigError(f"Invalid page range bounds '{part}' in '{spec}'.")
            pages.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ConfigError(f"Invalid page number '{part}' in '{spec}'.")
            page_num = int(part)
            if page_num < 1:
                raise ConfigError(f"Page numbers must be >= 1, got {page_num}.")
            pages.add(page_num)
    return pages


def _apply_dict_to_dataclass(instance: Any, data: dict[str, Any]) -> None:
    """Recursively update dataclass fields from a parsed YAML dictionary."""
    for key, value in data.items():
        if not hasattr(instance, key):
            raise ConfigError(f"Unknown configuration key: '{key}'.")
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _apply_dict_to_dataclass(current, value)
        else:
            setattr(instance, key, value)


def _validate_config(cfg: AppConfig) -> None:
    """Validate numeric bounds and enumerated options on AppConfig."""
    if cfg.processing.workers < 1:
        raise ConfigError("processing.workers must be >= 1.")
    if cfg.processing.timeout_seconds < 1:
        raise ConfigError("processing.timeout_seconds must be >= 1.")
    if not (3 <= cfg.processing.max_depth <= 6):
        raise ConfigError("processing.max_depth must be between 3 and 6.")
    if cfg.processing.watch_interval_seconds <= 0:
        raise ConfigError("processing.watch_interval_seconds must be > 0.")
    cfg.processing.formats = normalize_formats(cfg.processing.formats)

    if not (0.0 <= cfg.heading.confidence_threshold <= 1.0):
        raise ConfigError("heading.confidence_threshold must be between 0.0 and 1.0.")
    if cfg.heading.size_cluster_tolerance <= 0:
        raise ConfigError("heading.size_cluster_tolerance must be > 0.")
    if cfg.heading.max_heading_words < 1 or cfg.heading.max_heading_chars < 1:
        raise ConfigError("heading max word/char limits must be >= 1.")

    if not (0.0 <= cfg.cleaning.repeated_header_footer_min_ratio <= 1.0):
        raise ConfigError("cleaning.repeated_header_footer_min_ratio must be in [0, 1].")
    if not (0.0 < cfg.cleaning.header_zone_ratio < 0.5):
        raise ConfigError("cleaning.header_zone_ratio must be in (0, 0.5).")
    if not (0.0 < cfg.cleaning.footer_zone_ratio < 0.5):
        raise ConfigError("cleaning.footer_zone_ratio must be in (0, 0.5).")


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load configuration from defaults, optional YAML file, and CLI overrides."""
    cfg = AppConfig()
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise ConfigError(f"Configuration file not found: {path}")
        try:
            with path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"Top-level config in {path} must be a mapping.")
        _apply_dict_to_dataclass(cfg, loaded)

    if overrides:
        _apply_dict_to_dataclass(cfg, overrides)

    _validate_config(cfg)
    return cfg


def extraction_fingerprint(
    cfg: AppConfig,
    pages_spec: str | None = None,
    has_password: bool = False,
) -> str:
    """Compute a deterministic hash of options affecting generated outputs."""
    payload = {
        "processing": {
            "formats": cfg.processing.formats,
            "extract_images": cfg.processing.extract_images,
            "extract_tables_csv": cfg.processing.extract_tables_csv,
            "flat": cfg.processing.flat,
            "no_content": cfg.processing.no_content,
            "max_depth": cfg.processing.max_depth,
        },
        "cleaning": asdict(cfg.cleaning),
        "heading": asdict(cfg.heading),
        "hierarchy": asdict(cfg.hierarchy),
        "content": asdict(cfg.content),
        "pages": pages_spec or "",
        "has_password": has_password,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
