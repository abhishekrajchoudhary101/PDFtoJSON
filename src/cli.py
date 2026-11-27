"""Production-grade batch CLI, multiprocessing worker dispatch, caching, and watch mode."""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.config import (
    AppConfig,
    ConfigError,
    extraction_fingerprint,
    load_config,
    normalize_formats,
    parse_page_spec,
)
from src.exporters import export_debug, export_index, export_json, export_jsonl, export_markdown
from src.extractor import ExtractionError, compute_sha256, extract_pdf
from src.schema import build_error_payload
from src.validator import SchemaValidationError, assert_valid_document


@dataclass
class FileJobResult:
    """Outcome record for a single PDF processed in the batch."""

    source_file: str
    status: str  # "ok", "failed", "skipped"
    sha256: str = ""
    outputs: list[str] = None  # type: ignore[assignment]
    stats: dict[str, Any] = None  # type: ignore[assignment]
    error: dict[str, Any] | None = None
    processing_ms: int = 0

    def __post_init__(self) -> None:
        if self.outputs is None:
            self.outputs = []
        if self.stats is None:
            self.stats = {}

    def to_index_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "source_file": self.source_file,
            "status": self.status,
            "sha256": self.sha256,
            "processing_ms": self.processing_ms,
            "outputs": self.outputs,
        }
        if self.stats:
            entry["stats"] = self.stats
        if self.error:
            entry["error"] = self.error
        return entry


def _setup_logging(
    logs_dir: Path,
    cfg: AppConfig,
    *,
    verbose: bool = False,
    quiet: bool = False,
) -> logging.Logger:
    """Configure rotating file logger and console stream handler."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pdftojson")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        logs_dir / "run.log",
        maxBytes=cfg.logging.max_bytes,
        backupCount=cfg.logging.backup_count,
        encoding="utf-8",
    )
    file_level = logging.DEBUG if verbose else getattr(logging, cfg.logging.level.upper(), logging.INFO)
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stderr)
    if quiet:
        console_handler.setLevel(logging.ERROR)
    elif verbose:
        console_handler.setLevel(logging.DEBUG)
    else:
        console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def discover_pdfs(input_dir: Path) -> list[Path]:
    """Recursively discover all PDF files under input_dir in deterministic order."""
    pdfs = [
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf"
    ]
    pdfs.sort(key=lambda p: p.relative_to(input_dir).as_posix().lower())
    return pdfs


def _cache_file_path(cache_dir: Path, rel_source: Path) -> Path:
    import hashlib

    key = hashlib.sha256(rel_source.as_posix().encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{key}.json"


def _expected_output_paths(
    output_dir: Path,
    rel_source: Path,
    formats: list[str],
    debug_mode: bool,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if "json" in formats:
        paths["json"] = output_dir / "json" / rel_source.with_suffix(".json")
    if "jsonl" in formats:
        paths["jsonl"] = output_dir / "jsonl" / rel_source.with_suffix(".jsonl")
    if "md" in formats:
        paths["md"] = output_dir / "markdown" / rel_source.with_suffix(".md")
    if debug_mode:
        paths["debug"] = output_dir / "debug" / rel_source.with_suffix(".debug.json")
    return paths


def _check_cache_hit(
    pdf_path: Path,
    rel_source: Path,
    cache_dir: Path,
    output_dir: Path,
    cfg: AppConfig,
    opt_digest: str,
    debug_mode: bool,
) -> tuple[bool, str, list[str], dict[str, Any]]:
    """Return (is_hit, sha256, output_rel_paths, cached_stats)."""
    try:
        file_sha = compute_sha256(pdf_path)
    except OSError:
        return False, "", [], {}

    cache_path = _cache_file_path(cache_dir, rel_source)
    if not cache_path.exists():
        return False, file_sha, [], {}

    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, file_sha, [], {}

    if cached.get("sha256") != file_sha or cached.get("options_digest") != opt_digest:
        return False, file_sha, [], {}

    expected = _expected_output_paths(output_dir, rel_source, cfg.processing.formats, debug_mode)
    if not all(p.exists() for p in expected.values()):
        return False, file_sha, [], {}

    rel_outputs = [p.relative_to(output_dir).as_posix() for p in expected.values()]
    return True, file_sha, rel_outputs, cached.get("stats", {})


def _write_cache_entry(
    cache_dir: Path,
    rel_source: Path,
    sha256: str,
    opt_digest: str,
    outputs: list[str],
    stats: dict[str, Any],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_file_path(cache_dir, rel_source)
    payload = {
        "source_file": rel_source.as_posix(),
        "sha256": sha256,
        "options_digest": opt_digest,
        "outputs": outputs,
        "stats": stats,
    }
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _move_file_safe(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))


def _record_failure(
    *,
    pdf_path: Path,
    rel_source: Path,
    failed_dir: Path,
    error_code: str,
    message: str,
    sha256: str,
    move_failed: bool,
    elapsed_ms: int,
    details: dict[str, Any] | None = None,
) -> FileJobResult:
    error_payload = build_error_payload(
        error_code=error_code,
        message=message,
        source_file=rel_source.as_posix(),
        sha256=sha256,
        details=details,
    )
    err_json_path = failed_dir / rel_source.with_suffix(".error.json")
    err_json_path.parent.mkdir(parents=True, exist_ok=True)
    err_json_path.write_text(
        json.dumps(error_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if move_failed and pdf_path.exists():
        _move_file_safe(pdf_path, failed_dir / rel_source)
    return FileJobResult(
        source_file=rel_source.as_posix(),
        status="failed",
        sha256=sha256,
        error=error_payload,
        processing_ms=elapsed_ms,
    )


def _process_single_pdf(job: dict[str, Any]) -> FileJobResult:
    """Execute extraction, schema validation, export, caching, and file moves for one PDF."""
    pdf_path = Path(job["pdf_path"])
    rel_source = Path(job["rel_source"])
    output_dir = Path(job["output_dir"])
    processed_dir = Path(job["processed_dir"])
    failed_dir = Path(job["failed_dir"])
    cache_dir = Path(job["cache_dir"])
    cfg: AppConfig = job["cfg"]
    pages_filter: set[int] | None = job["pages_filter"]
    password: str | None = job["password"]
    debug_mode: bool = job["debug_mode"]
    opt_digest: str = job["opt_digest"]

    t0 = time.perf_counter()
    sha256 = ""
    try:
        sha256 = compute_sha256(pdf_path)
    except OSError:
        sha256 = ""

    deadline = time.monotonic() + float(cfg.processing.timeout_seconds)
    try:
        result = extract_pdf(
            pdf_path,
            rel_source=rel_source,
            output_dir=output_dir,
            cfg=cfg,
            pages_filter=pages_filter,
            password=password,
            deadline_monotonic=deadline,
        )
        assert_valid_document(result.document)

        expected = _expected_output_paths(
            output_dir, rel_source, cfg.processing.formats, debug_mode
        )
        written_outputs: list[str] = []
        if "json" in expected:
            export_json(result.document, expected["json"])
            written_outputs.append(expected["json"].relative_to(output_dir).as_posix())
        if "jsonl" in expected:
            export_jsonl(result.document, expected["jsonl"])
            written_outputs.append(expected["jsonl"].relative_to(output_dir).as_posix())
        if "md" in expected:
            export_markdown(result.document, expected["md"])
            written_outputs.append(expected["md"].relative_to(output_dir).as_posix())
        if "debug" in expected:
            export_debug(result.debug_info, expected["debug"])
            written_outputs.append(expected["debug"].relative_to(output_dir).as_posix())

        _write_cache_entry(
            cache_dir,
            rel_source,
            result.document["sha256"],
            opt_digest,
            written_outputs,
            result.document["stats"],
        )

        if cfg.processing.move_processed and pdf_path.exists():
            _move_file_safe(pdf_path, processed_dir / rel_source)

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        return FileJobResult(
            source_file=rel_source.as_posix(),
            status="ok",
            sha256=result.document["sha256"],
            outputs=written_outputs,
            stats=result.document["stats"],
            processing_ms=elapsed_ms,
        )

    except ExtractionError as exc:
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        return _record_failure(
            pdf_path=pdf_path,
            rel_source=rel_source,
            failed_dir=failed_dir,
            error_code=exc.error_code,
            message=str(exc),
            sha256=sha256,
            move_failed=cfg.processing.move_failed,
            elapsed_ms=elapsed_ms,
        )
    except SchemaValidationError as exc:
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        return _record_failure(
            pdf_path=pdf_path,
            rel_source=rel_source,
            failed_dir=failed_dir,
            error_code="schema_validation_failed",
            message=str(exc),
            sha256=sha256,
            move_failed=cfg.processing.move_failed,
            elapsed_ms=elapsed_ms,
            details={"errors": exc.errors[:10]},
        )
    except Exception as exc:
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        return _record_failure(
            pdf_path=pdf_path,
            rel_source=rel_source,
            failed_dir=failed_dir,
            error_code="unexpected_error",
            message=f"{type(exc).__name__}: {exc}",
            sha256=sha256,
            move_failed=cfg.processing.move_failed,
            elapsed_ms=elapsed_ms,
        )


def _print_summary_table(results: list[FileJobResult], total_ms: int, quiet: bool) -> None:
    if quiet:
        return
    ok_cnt = sum(1 for r in results if r.status == "ok")
    fail_cnt = sum(1 for r in results if r.status == "failed")
    skip_cnt = sum(1 for r in results if r.status == "skipped")
    headings_cnt = sum(int(r.stats.get("headings", 0)) for r in results if r.status == "ok")
    words_cnt = sum(int(r.stats.get("words", 0)) for r in results if r.status == "ok")

    rows = [
        ("Files OK", str(ok_cnt)),
        ("Files Failed", str(fail_cnt)),
        ("Files Skipped", str(skip_cnt)),
        ("Total Files", str(len(results))),
        ("Headings Extracted", str(headings_cnt)),
        ("Words Extracted", str(words_cnt)),
        ("Total Time", f"{total_ms / 1000.0:.2f}s ({total_ms} ms)"),
    ]
    col1_w = max(len(r[0]) for r in rows) + 2
    col2_w = max(len(r[1]) for r in rows) + 2
    border = f"+-{'-' * col1_w}-+-{'-' * col2_w}-+"
    print(border)
    print(f"| {'Metric'.ljust(col1_w)} | {'Value'.ljust(col2_w)} |")
    print(border)
    for k, v in rows:
        print(f"| {k.ljust(col1_w)} | {v.ljust(col2_w)} |")
    print(border)


def run_batch(
    *,
    input_dir: Path,
    output_dir: Path,
    processed_dir: Path,
    failed_dir: Path,
    logs_dir: Path,
    cache_dir: Path,
    cfg: AppConfig,
    pages_filter: set[int] | None = None,
    pages_spec: str | None = None,
    password: str | None = None,
    debug_mode: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    quiet: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[int, list[FileJobResult]]:
    """Run one batch pass over input_dir and return (exit_code, results)."""
    t_batch_start = time.perf_counter()
    if logger is None:
        logger = _setup_logging(logs_dir, cfg, verbose=verbose, quiet=quiet)

    pdfs = discover_pdfs(input_dir)
    opt_digest = extraction_fingerprint(
        cfg, pages_spec=pages_spec, has_password=(password is not None)
    )

    if dry_run:
        dry_results: list[FileJobResult] = []
        for pdf in pdfs:
            rel = pdf.relative_to(input_dir)
            hit, sha, outs, _stats = (
                _check_cache_hit(
                    pdf, rel, cache_dir, output_dir, cfg, opt_digest, debug_mode
                )
                if (cfg.processing.skip_existing and not cfg.processing.force)
                else (False, "", [], {})
            )
            action = "SKIP (cached)" if hit else f"PROCESS -> {','.join(cfg.processing.formats)}"
            if not quiet:
                print(f"[DRY-RUN] {rel.as_posix()} : {action}")
            dry_results.append(
                FileJobResult(
                    source_file=rel.as_posix(),
                    status="skipped" if hit else "ok",
                    sha256=sha,
                    outputs=outs,
                )
            )
        if not quiet:
            print(f"[DRY-RUN] Total PDFs discovered: {len(pdfs)}")
        return 0, dry_results

    if not pdfs:
        logger.info("No PDF files found in %s", input_dir)
        export_index([], output_dir / "index.json", total_ms=0)
        _print_summary_table([], 0, quiet)
        return 0, []

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)
    if cfg.processing.move_processed:
        processed_dir.mkdir(parents=True, exist_ok=True)

    results_by_source: dict[str, FileJobResult] = {}
    jobs_to_run: list[dict[str, Any]] = []

    for pdf in pdfs:
        rel = pdf.relative_to(input_dir)
        if cfg.processing.skip_existing and not cfg.processing.force:
            hit, sha, outs, cached_stats = _check_cache_hit(
                pdf, rel, cache_dir, output_dir, cfg, opt_digest, debug_mode
            )
            if hit:
                logger.info("Skipping unchanged cached PDF: %s", rel.as_posix())
                results_by_source[rel.as_posix()] = FileJobResult(
                    source_file=rel.as_posix(),
                    status="skipped",
                    sha256=sha,
                    outputs=outs,
                    stats=cached_stats,
                )
                continue

        jobs_to_run.append(
            {
                "pdf_path": str(pdf),
                "rel_source": str(rel),
                "output_dir": str(output_dir),
                "processed_dir": str(processed_dir),
                "failed_dir": str(failed_dir),
                "cache_dir": str(cache_dir),
                "cfg": cfg,
                "pages_filter": pages_filter,
                "password": password,
                "debug_mode": debug_mode,
                "opt_digest": opt_digest,
            }
        )

    workers = min(cfg.processing.workers, max(len(jobs_to_run), 1))
    progress_disabled = quiet or len(jobs_to_run) == 0

    if workers <= 1:
        for job in tqdm(
            jobs_to_run,
            desc="Converting PDFs",
            unit="pdf",
            disable=progress_disabled,
        ):
            res = _process_single_pdf(job)
            results_by_source[res.source_file] = res
            if res.status == "ok":
                logger.info(
                    "Converted %s (%d headings, %d words, %d ms)",
                    res.source_file,
                    res.stats.get("headings", 0),
                    res.stats.get("words", 0),
                    res.processing_ms,
                )
            else:
                logger.error(
                    "Failed %s [%s]: %s",
                    res.source_file,
                    (res.error or {}).get("error", "unknown"),
                    (res.error or {}).get("message", ""),
                )
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
            futures = [(job, pool.submit(_process_single_pdf, job)) for job in jobs_to_run]
            for job, fut in tqdm(
                futures,
                desc="Converting PDFs",
                unit="pdf",
                disable=progress_disabled,
            ):
                rel_path = Path(job["rel_source"])
                pdf_path = Path(job["pdf_path"])
                try:
                    res = fut.result(timeout=float(cfg.processing.timeout_seconds))
                except FuturesTimeoutError:
                    fut.cancel()
                    res = _record_failure(
                        pdf_path=pdf_path,
                        rel_source=rel_path,
                        failed_dir=failed_dir,
                        error_code="timeout",
                        message=f"Processing exceeded {cfg.processing.timeout_seconds}s timeout.",
                        sha256="",
                        move_failed=cfg.processing.move_failed,
                        elapsed_ms=int(cfg.processing.timeout_seconds * 1000),
                    )
                except Exception as exc:
                    res = _record_failure(
                        pdf_path=pdf_path,
                        rel_source=rel_path,
                        failed_dir=failed_dir,
                        error_code="worker_error",
                        message=f"{type(exc).__name__}: {exc}",
                        sha256="",
                        move_failed=cfg.processing.move_failed,
                        elapsed_ms=0,
                    )

                results_by_source[res.source_file] = res
                if res.status == "ok":
                    logger.info(
                        "Converted %s (%d headings, %d words, %d ms)",
                        res.source_file,
                        res.stats.get("headings", 0),
                        res.stats.get("words", 0),
                        res.processing_ms,
                    )
                else:
                    logger.error(
                        "Failed %s [%s]: %s",
                        res.source_file,
                        (res.error or {}).get("error", "unknown"),
                        (res.error or {}).get("message", ""),
                    )

    ordered_results = [
        results_by_source[key] for key in sorted(results_by_source.keys(), key=str.lower)
    ]
    total_ms = int(round((time.perf_counter() - t_batch_start) * 1000))
    index_entries = [r.to_index_entry() for r in ordered_results]
    export_index(index_entries, output_dir / "index.json", total_ms=total_ms)
    _print_summary_table(ordered_results, total_ms, quiet)

    has_failures = any(r.status == "failed" for r in ordered_results)
    return (1 if has_failures else 0), ordered_results


def watch_loop(
    *,
    input_dir: Path,
    output_dir: Path,
    processed_dir: Path,
    failed_dir: Path,
    logs_dir: Path,
    cache_dir: Path,
    cfg: AppConfig,
    pages_filter: set[int] | None,
    pages_spec: str | None,
    password: str | None,
    debug_mode: bool,
    verbose: bool,
    quiet: bool,
    max_cycles: int | None = None,
) -> int:
    """Poll input_dir continuously and convert newly added or modified PDFs."""
    logger = _setup_logging(logs_dir, cfg, verbose=verbose, quiet=quiet)
    cfg.processing.skip_existing = True
    seen_mtimes: dict[str, tuple[int, int]] = {}
    cycles = 0
    last_exit = 0

    if not quiet:
        print(f"Watching {input_dir} every {cfg.processing.watch_interval_seconds}s (Ctrl+C to stop)...")
    logger.info("Watch mode started on %s", input_dir)

    try:
        while max_cycles is None or cycles < max_cycles:
            cycles += 1
            current_pdfs = discover_pdfs(input_dir)
            changed = False
            current_state: dict[str, tuple[int, int]] = {}
            for pdf in current_pdfs:
                try:
                    st = pdf.stat()
                    sig = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue
                rel_key = pdf.relative_to(input_dir).as_posix()
                current_state[rel_key] = sig
                if seen_mtimes.get(rel_key) != sig:
                    changed = True

            if changed or (cycles == 1 and current_pdfs):
                exit_code, _res = run_batch(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    processed_dir=processed_dir,
                    failed_dir=failed_dir,
                    logs_dir=logs_dir,
                    cache_dir=cache_dir,
                    cfg=cfg,
                    pages_filter=pages_filter,
                    pages_spec=pages_spec,
                    password=password,
                    debug_mode=debug_mode,
                    dry_run=False,
                    verbose=verbose,
                    quiet=quiet,
                    logger=logger,
                )
                if exit_code != 0:
                    last_exit = exit_code
                seen_mtimes = current_state

            if max_cycles is not None and cycles >= max_cycles:
                break
            time.sleep(cfg.processing.watch_interval_seconds)
    except KeyboardInterrupt:
        if not quiet:
            print("\nWatch mode stopped by user.")
        logger.info("Watch mode stopped by KeyboardInterrupt.")

    return last_exit


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pdftojson",
        description="Deterministic, rule-based PDF-to-JSON hierarchy converter (batch-first).",
    )
    parser.add_argument("--input", default=None, help="Input directory containing PDFs (recursive).")
    parser.add_argument("--output", default=None, help="Output directory root.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel worker processes.")
    parser.add_argument(
        "--format",
        dest="output_format",
        default=None,
        choices=["json", "jsonl", "md", "all"],
        help="Output format: json, jsonl, md, or all.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        choices=[3, 4, 5, 6],
        help="Maximum heading depth (3..6, default 3).",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help="1-indexed page filter (e.g. '1-10,15').",
    )
    parser.add_argument("--password", default=None, help="Password for encrypted PDFs.")
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Emit flat heading list in outline instead of nested tree.",
    )
    parser.add_argument(
        "--no-content",
        action="store_true",
        help="Extract headings only without content items.",
    )
    parser.add_argument(
        "--extract-images",
        action="store_true",
        default=None,
        help="Extract embedded images to output/images/.",
    )
    parser.add_argument(
        "--extract-tables-csv",
        action="store_true",
        default=None,
        help="Export extracted tables as CSV files to output/tables_csv/.",
    )
    parser.add_argument(
        "--move-processed",
        action="store_true",
        default=None,
        help="Move successfully converted PDFs to processed/.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=None,
        help="Skip PDFs whose SHA-256 and options match cached outputs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=None,
        help="Force re-processing even if cached outputs exist.",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Continuously monitor input/ and auto-convert new PDFs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be processed or skipped without writing outputs.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write font-size histograms and heading scoring debug reports.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    parser.add_argument("--quiet", action="store_true", help="Suppress non-error console output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 (ok), 1 (partial failures), or 2 (fatal)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        if code == 0:
            return 0
        return 2

    try:
        config_path = Path(args.config) if args.config else None
        if config_path is not None and not config_path.exists() and args.config == "config.yaml":
            config_path = None
        cfg = load_config(config_path=config_path)

        if args.workers is not None:
            cfg.processing.workers = args.workers
        if args.output_format is not None:
            cfg.processing.formats = normalize_formats(args.output_format)
        if args.max_depth is not None:
            cfg.processing.max_depth = args.max_depth
        if args.flat:
            cfg.processing.flat = True
        if args.no_content:
            cfg.processing.no_content = True
        if args.extract_images is True:
            cfg.processing.extract_images = True
        if args.extract_tables_csv is True:
            cfg.processing.extract_tables_csv = True
        if args.move_processed is True:
            cfg.processing.move_processed = True
        if args.skip_existing is True:
            cfg.processing.skip_existing = True
        if args.force is True:
            cfg.processing.force = True

        # Re-validate after CLI overrides.
        if cfg.processing.workers < 1:
            raise ConfigError("--workers must be >= 1.")
        if not (3 <= cfg.processing.max_depth <= 6):
            raise ConfigError("--max-depth must be between 3 and 6.")

        pages_filter = parse_page_spec(args.pages)
    except ConfigError as exc:
        print(f"Fatal configuration error: {exc}", file=sys.stderr)
        return 2

    input_dir = Path(args.input or cfg.paths.input_dir)
    output_dir = Path(args.output or cfg.paths.output_dir)
    processed_dir = Path(cfg.paths.processed_dir)
    failed_dir = Path(cfg.paths.failed_dir)
    logs_dir = Path(cfg.paths.logs_dir)
    cache_dir = Path(cfg.paths.cache_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        print(
            f"Fatal error: input directory does not exist or is not a directory: {input_dir}",
            file=sys.stderr,
        )
        return 2

    try:
        if args.watch:
            return watch_loop(
                input_dir=input_dir,
                output_dir=output_dir,
                processed_dir=processed_dir,
                failed_dir=failed_dir,
                logs_dir=logs_dir,
                cache_dir=cache_dir,
                cfg=cfg,
                pages_filter=pages_filter,
                pages_spec=args.pages,
                password=args.password,
                debug_mode=args.debug,
                verbose=args.verbose,
                quiet=args.quiet,
            )

        exit_code, _results = run_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            processed_dir=processed_dir,
            failed_dir=failed_dir,
            logs_dir=logs_dir,
            cache_dir=cache_dir,
            cfg=cfg,
            pages_filter=pages_filter,
            pages_spec=args.pages,
            password=args.password,
            debug_mode=args.debug,
            dry_run=args.dry_run,
            verbose=args.verbose,
            quiet=args.quiet,
        )
        return exit_code
    except Exception as exc:
        print(f"Fatal error: {exc}", file=sys.stderr)
        return 2
