"""End-to-end integration tests over generated PDFs and CLI modes."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

from src.cli import main as cli_main, watch_loop
from src.config import AppConfig, load_config
from src.extractor import ExtractionError, extract_pdf
from src.validator import validate_document
from tests.conftest import (
    create_bookmarked_pdf,
    create_corrupted_pdf,
    create_encrypted_pdf,
    create_heuristic_numbered_pdf,
    create_multicolumn_pdf,
    create_rich_content_pdf,
    create_rotated_mixed_pdf,
    create_rtl_pdf,
    create_scanned_pdf,
    create_table_heavy_pdf,
)


def _write_test_config(tmp_path: Path, **overrides: object) -> Path:
    cfg_path = tmp_path / "config.yaml"
    processed_dir = (tmp_path / "processed").as_posix()
    failed_dir = (tmp_path / "failed").as_posix()
    logs_dir = (tmp_path / "logs").as_posix()
    cache_dir = (tmp_path / "cache").as_posix()
    lines = [
        "paths:",
        f"  processed_dir: '{processed_dir}'",
        f"  failed_dir: '{failed_dir}'",
        f"  logs_dir: '{logs_dir}'",
        f"  cache_dir: '{cache_dir}'",
    ]
    if overrides:
        lines.append("processing:")
        for k, v in overrides.items():
            lines.append(f"  {k}: {json.dumps(v)}")
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def test_bookmarked_pdf_extraction_and_schema(tmp_path: Path) -> None:
    pdf = create_bookmarked_pdf(tmp_path / "in" / "bookmarked.pdf")
    res = extract_pdf(
        pdf,
        rel_source=Path("bookmarked.pdf"),
        output_dir=tmp_path / "out",
        cfg=AppConfig(),
    )
    doc = res.document
    assert validate_document(doc) == []
    assert doc["title"] == "System Architecture Guide"
    assert doc["metadata"]["author"] == "Engineering Team"
    assert doc["outline"][0]["heading"] == "Preamble"
    h1_overview = doc["outline"][1]
    assert h1_overview["heading"] == "1. Overview"
    assert h1_overview["level"] == "H1"
    assert h1_overview["children"][0]["heading"] == "1.1 Goals"
    assert h1_overview["children"][0]["level"] == "H2"
    # Verify URI link attached to paragraph.
    para = h1_overview["content"][0]
    assert para["type"] == "paragraph"
    assert any(lnk.get("uri") == "https://example.org" for lnk in para.get("links", []))


def test_heuristic_numbered_pdf_cleaning_and_debug(tmp_path: Path) -> None:
    pdf = create_heuristic_numbered_pdf(tmp_path / "in" / "numbered.pdf")
    cfg = AppConfig()
    res = extract_pdf(
        pdf,
        rel_source=Path("numbered.pdf"),
        output_dir=tmp_path / "out",
        cfg=cfg,
    )
    doc = res.document
    assert validate_document(doc) == []

    headings = [item["heading"] for item in doc["toc"]]
    assert "Preamble" in headings
    assert any("Introduction to Deterministic Extraction" in h for h in headings)
    assert "1.1.1 Deep Dive" in headings
    assert "2. Architecture" in headings
    # False positives rejected.
    assert "2026-11-27" not in headings
    assert not any(h.startswith("Figure 1") for h in headings)
    assert "DRAFT" not in headings

    # Verify dehyphenation + ligature cleanup in Preamble.
    preamble_text = doc["outline"][0]["content"][0]["text"]
    assert "file processing" in preamble_text
    assert "flow normalization" in preamble_text

    # Verify repeated header/footer/disclaimer/page numbers stripped across doc text.
    all_json_str = json.dumps(doc, ensure_ascii=False)
    assert "ACME Technical Specification" not in all_json_str
    assert "Internal Use Only" not in all_json_str
    assert "Page 1 of 3" not in all_json_str

    # Verify level jump repaired (1.1.1 -> H2 under H1).
    intro_node = next(n for n in doc["outline"] if "Introduction" in n["heading"])
    assert intro_node["children"][0]["heading"] == "1.1.1 Deep Dive"
    assert intro_node["children"][0]["level"] == "H2"

    # Verify unique IDs and slugs on duplicate "Deep Dive".
    ids = [t["id"] for t in doc["toc"]]
    assert len(ids) == len(set(ids))

    # Verify debug telemetry.
    assert res.debug_info["body_size"] > 0
    assert len(res.debug_info["font_size_histogram"]) > 0
    assert res.debug_info["rejected_count"] >= 2


def test_multicolumn_reading_order(tmp_path: Path) -> None:
    pdf = create_multicolumn_pdf(tmp_path / "in" / "cols.pdf")
    res = extract_pdf(
        pdf,
        rel_source=Path("cols.pdf"),
        output_dir=tmp_path / "out",
        cfg=AppConfig(),
    )
    doc = res.document
    assert validate_document(doc) == []
    toc_headings = [t["heading"] for t in doc["toc"]]
    left_idx = toc_headings.index("1. Left Column First")
    right_idx = toc_headings.index("2. Right Column Second")
    assert left_idx < right_idx


def test_rich_content_types_and_images(tmp_path: Path) -> None:
    pdf = create_rich_content_pdf(tmp_path / "in" / "rich.pdf")
    out_dir = tmp_path / "out"
    res = extract_pdf(
        pdf,
        rel_source=Path("rich.pdf"),
        output_dir=out_dir,
        cfg=AppConfig(),
    )
    doc = res.document
    assert validate_document(doc) == []
    sec = doc["outline"][0]
    types = {item["type"] for item in sec["content"]}
    assert {"paragraph", "list", "quote", "code", "image", "figure_caption", "footnote"}.issubset(
        types
    )
    list_block = next(item for item in sec["content"] if item["type"] == "list")
    assert list_block["ordered"] is False
    assert isinstance(list_block["items"][0], dict)
    assert len(list_block["items"][0]["children"]) == 2
    img_block = next(item for item in sec["content"] if item["type"] == "image")
    assert (out_dir / img_block["path"]).exists()


def test_table_heavy_and_csv_export(tmp_path: Path) -> None:
    pdf = create_table_heavy_pdf(tmp_path / "in" / "tables.pdf")
    cfg = AppConfig()
    cfg.processing.extract_tables_csv = True
    out_dir = tmp_path / "out"
    res = extract_pdf(
        pdf,
        rel_source=Path("tables.pdf"),
        output_dir=out_dir,
        cfg=cfg,
    )
    doc = res.document
    assert validate_document(doc) == []
    assert doc["stats"]["tables"] >= 1
    tbl = next(item for item in doc["outline"][0]["content"] if item["type"] == "table")
    assert tbl["header"] == ["Metric", "Q1", "Q2"]
    assert len(tbl["rows"]) == 3
    csv_file = out_dir / tbl["csv_path"]
    assert csv_file.exists()
    with csv_file.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["Metric", "Q1", "Q2"]


def test_rotated_and_rtl_pdfs(tmp_path: Path) -> None:
    rot_pdf = create_rotated_mixed_pdf(tmp_path / "in" / "rot.pdf")
    rot_doc = extract_pdf(
        rot_pdf, rel_source=Path("rot.pdf"), output_dir=tmp_path / "out", cfg=AppConfig()
    ).document
    assert validate_document(rot_doc) == []
    assert len(rot_doc["toc"]) >= 2

    rtl_pdf = create_rtl_pdf(tmp_path / "in" / "rtl.pdf")
    rtl_doc = extract_pdf(
        rtl_pdf, rel_source=Path("rtl.pdf"), output_dir=tmp_path / "out", cfg=AppConfig()
    ).document
    assert validate_document(rtl_doc) == []
    assert "مرحبا بكم في اختبار" in json.dumps(rtl_doc, ensure_ascii=False)


def test_cli_batch_failures_scanned_encrypted_cache_and_formats(tmp_path: Path) -> None:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    create_bookmarked_pdf(in_dir / "sub" / "good.pdf")
    create_scanned_pdf(in_dir / "scanned.pdf")
    create_encrypted_pdf(in_dir / "locked.pdf", password="secret")
    create_corrupted_pdf(in_dir / "broken.pdf")
    cfg_path = _write_test_config(tmp_path)

    # Mixed batch: good succeeds, scanned/locked/broken fail cleanly -> exit code 1.
    rc = cli_main(
        [
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--format",
            "all",
            "--debug",
            "--quiet",
        ]
    )
    assert rc == 1
    assert (out_dir / "json" / "sub" / "good.json").exists()
    assert (out_dir / "jsonl" / "sub" / "good.jsonl").exists()
    assert (out_dir / "markdown" / "sub" / "good.md").exists()
    assert (out_dir / "debug" / "sub" / "good.debug.json").exists()
    assert (out_dir / "index.json").exists()
    assert (tmp_path / "logs" / "run.log").exists()

    # Check failed/ artifacts including exact no_text_layer error code.
    scanned_err = json.loads((tmp_path / "failed" / "scanned.error.json").read_text("utf-8"))
    assert scanned_err["error"] == "no_text_layer"
    assert (tmp_path / "failed" / "scanned.pdf").exists()
    assert (tmp_path / "failed" / "broken.error.json").exists()
    locked_err = json.loads((tmp_path / "failed" / "locked.error.json").read_text("utf-8"))
    assert locked_err["error"] == "encrypted_pdf"

    # Re-run with --skip-existing on remaining good file -> exit 0 and skipped!
    rc2 = cli_main(
        [
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--format",
            "all",
            "--debug",
            "--skip-existing",
            "--quiet",
        ]
    )
    assert rc2 == 0
    idx = json.loads((out_dir / "index.json").read_text("utf-8"))
    assert idx["summary"]["skipped"] == 1

    # Test encrypted PDF unlocked via --password and --move-processed.
    enc_in = tmp_path / "enc_in"
    enc_out = tmp_path / "enc_out"
    create_encrypted_pdf(enc_in / "unlocked.pdf", password="secret")
    rc3 = cli_main(
        [
            "--input",
            str(enc_in),
            "--output",
            str(enc_out),
            "--config",
            str(cfg_path),
            "--password",
            "secret",
            "--move-processed",
            "--quiet",
        ]
    )
    assert rc3 == 0
    assert (enc_out / "json" / "unlocked.json").exists()
    assert (tmp_path / "processed" / "unlocked.pdf").exists()
    assert not (enc_in / "unlocked.pdf").exists()


def test_cli_flags_flat_nocontent_pages_dryrun_and_workers(tmp_path: Path) -> None:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    create_bookmarked_pdf(in_dir / "a.pdf")
    create_heuristic_numbered_pdf(in_dir / "b.pdf")
    cfg_path = _write_test_config(tmp_path)

    # Dry-run writes nothing.
    rc_dry = cli_main(
        [
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--dry-run",
            "--quiet",
        ]
    )
    assert rc_dry == 0
    assert not (out_dir / "index.json").exists()

    # Multiprocessing via real subprocess entrypoint `python src/main.py --workers 2 --flat --no-content --pages 1`.
    proc = subprocess.run(
        [
            sys.executable,
            "src/main.py",
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--config",
            str(cfg_path),
            "--workers",
            "2",
            "--flat",
            "--no-content",
            "--pages",
            "1",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    a_json = json.loads((out_dir / "json" / "a.json").read_text("utf-8"))
    assert validate_document(a_json) == []
    assert all(node["children"] == [] and node["content"] == [] for node in a_json["outline"])
    # Page 2 heading ("2. Deployment") filtered out by --pages 1.
    assert all(t["page"] == 1 for t in a_json["toc"])

    # Fatal exit code 2 on missing input directory.
    rc_fatal = cli_main(["--input", str(tmp_path / "does_not_exist"), "--quiet"])
    assert rc_fatal == 2


def test_pdfplumber_fallback_table_extraction(tmp_path: Path) -> None:
    pdf = create_table_heavy_pdf(tmp_path / "in" / "tbl_fallback.pdf")
    cfg = AppConfig()
    cfg.content.table_fallback_pdfplumber = True
    with patch("src.tables._extract_with_pymupdf", return_value=[]):
        res = extract_pdf(
            pdf,
            rel_source=Path("tbl_fallback.pdf"),
            output_dir=tmp_path / "out",
            cfg=cfg,
        )
    doc = res.document
    assert validate_document(doc) == []
    assert doc["stats"]["tables"] >= 1
    tbl = next(item for item in doc["outline"][0]["content"] if item["type"] == "table")
    assert tbl["header"] == ["Metric", "Q1", "Q2"]
    assert len(tbl["rows"]) == 3


def test_per_file_timeout_and_watch_loop(tmp_path: Path) -> None:
    in_dir = tmp_path / "watch_in"
    out_dir = tmp_path / "watch_out"
    create_bookmarked_pdf(in_dir / "watch_doc.pdf")
    cfg_path = _write_test_config(tmp_path)
    cfg = load_config(cfg_path)
    cfg.processing.watch_interval_seconds = 0.05

    rc_watch = watch_loop(
        input_dir=in_dir,
        output_dir=out_dir,
        processed_dir=tmp_path / "processed",
        failed_dir=tmp_path / "failed",
        logs_dir=tmp_path / "logs",
        cache_dir=tmp_path / "cache",
        cfg=cfg,
        pages_filter=None,
        pages_spec=None,
        password=None,
        debug_mode=False,
        verbose=False,
        quiet=True,
        max_cycles=1,
    )
    assert rc_watch == 0
    assert (out_dir / "json" / "watch_doc.json").exists()

    # Verify expired deadline raises ExtractionError("timeout").
    try:
        extract_pdf(
            in_dir / "watch_doc.pdf",
            rel_source=Path("watch_doc.pdf"),
            output_dir=out_dir,
            cfg=cfg,
            deadline_monotonic=time.monotonic() - 1.0,
        )
        raise AssertionError("Expected timeout ExtractionError")
    except ExtractionError as exc:
        assert exc.error_code == "timeout"
