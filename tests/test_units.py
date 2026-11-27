"""Unit tests for cleaner, config, validator, and hierarchy modules."""

from __future__ import annotations

import pytest

from src.cleaner import (
    NoiseDetector,
    PageLineStub,
    clean_text,
    dehyphenate_lines,
    is_page_number_text,
)
from src.config import AppConfig, ConfigError, parse_page_spec
from src.heading_detector import DetectedHeading
from src.hierarchy import build_document_structure
from src.validator import SchemaValidationError, assert_valid_document, validate_document


def test_clean_text_ligatures_and_unicode() -> None:
    raw = "ﬁle ﬂow ﬀ ﬃ ﬄ \u00a0  hello\u200b   world"
    assert clean_text(raw) == "file flow ff ffi ffl hello world"


def test_dehyphenate_lines_preserves_compounds_and_joins_wraps() -> None:
    lines = ["This deterministic pro-", "cessing handles well-", "known patterns."]
    assert dehyphenate_lines(lines) == "This deterministic processing handles well- known patterns."


def test_page_number_and_cross_page_noise_detector() -> None:
    assert is_page_number_text("Page 3 of 10", in_edge_zone=False)
    assert is_page_number_text("- 12 -", in_edge_zone=True)
    assert not is_page_number_text("2026", in_edge_zone=False)

    cfg = AppConfig().cleaning
    detector = NoiseDetector(cfg)
    stubs: list[PageLineStub] = []
    for p in range(1, 5):
        stubs.append(
            PageLineStub(
                page_num=p,
                line_index=1,
                text="ACME Spec",
                bbox=(50, 20, 200, 32),
                page_width=595,
                page_height=842,
            )
        )
        stubs.append(
            PageLineStub(
                page_num=p,
                line_index=2,
                text=f"Body paragraph page {p}",
                bbox=(50, 200, 500, 220),
                page_width=595,
                page_height=842,
            )
        )
        stubs.append(
            PageLineStub(
                page_num=p,
                line_index=3,
                text=f"Page {p} of 4",
                bbox=(450, 800, 540, 815),
                page_width=595,
                page_height=842,
            )
        )
    noise = detector.detect_noise(stubs, total_pages=4)
    assert (1, 1) in noise and noise[(1, 1)] == "repeated_header"
    assert (2, 3) in noise and noise[(2, 3)] == "page_number"
    assert (1, 2) not in noise


def test_parse_page_spec_valid_and_invalid() -> None:
    assert parse_page_spec("1-3,5") == {1, 2, 3, 5}
    assert parse_page_spec(None) is None
    with pytest.raises(ConfigError):
        parse_page_spec("0-3")
    with pytest.raises(ConfigError):
        parse_page_spec("5-2")
    with pytest.raises(ConfigError):
        parse_page_spec("abc")


def test_hierarchy_level_jump_repair_and_unique_slugs() -> None:
    cfg = AppConfig()
    cfg.processing.max_depth = 4
    cfg.hierarchy.fix_level_jumps = True

    headings = [
        DetectedHeading(1, "Intro", 1, (0, 50, 100, 70), 0.9, "heuristic"),
        DetectedHeading(4, "Deep", 1, (0, 100, 100, 120), 0.85, "heuristic"),
        DetectedHeading(4, "Deep", 2, (0, 60, 100, 80), 0.85, "heuristic"),
    ]
    doc = build_document_structure(
        title="Test",
        source_file="test.pdf",
        sha256="a" * 64,
        metadata={"author": "", "created": "", "page_count": 2, "file_size": 100},
        headings=headings,
        heading_contents=[
            [{"type": "paragraph", "text": "Hello world", "page": 1}],
            [{"type": "paragraph", "text": "Child one", "page": 1}],
            [{"type": "paragraph", "text": "Child two", "page": 2}],
        ],
        preamble_items=[{"type": "paragraph", "text": "Pre text", "page": 1}],
        warnings=[],
        cfg=cfg,
        processing_ms=12,
    )
    assert validate_document(doc) == []
    assert doc["outline"][0]["heading"] == "Preamble"
    intro = doc["outline"][1]
    assert intro["level"] == "H1"
    assert intro["children"][0]["level"] == "H2"
    assert intro["children"][0]["slug"] == "deep"
    assert intro["children"][1]["slug"] == "deep-2"
    assert intro["page_end"] == 2


def test_validator_rejects_invalid_payload() -> None:
    bad_doc = {"schema_version": "1.0", "title": "Broken"}
    errors = validate_document(bad_doc)
    assert len(errors) > 0
    with pytest.raises(SchemaValidationError):
        assert_valid_document(bad_doc)
