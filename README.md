# PDFtoJSON — Deterministic Rule-Based PDF-to-JSON Converter

Production-grade, offline, CPU-only CLI tool for converting PDFs in batch into a validated `H1`–`H6` JSON hierarchy (plus optional Markdown, JSONL, extracted PNGs, CSV tables, and debug telemetry) using pure deterministic heuristics. Zero AI/ML/LLM/NLP models and zero network calls.

## Features

- **Bookmark-first extraction** (`doc.get_toc()`) with y-position content attachment.
- **Heuristic fallback** when no PDF bookmarks exist:
  - Character-weighted body font size detection (`mode`) + hierarchical larger-size clustering up to `--max-depth`.
  - Weighted confidence scoring (`0.0–1.0`): font size ratio, bold, ALL CAPS, numbering (`1.`, `1.1`, `1.1.1`, `Chapter X`, `Section X`, `I.`, `A.`, `(a)`), short length, no trailing period, vertical gap above, centered alignment, font-family & color shifts.
  - Numbering depth overrides font size when explicit numbering exists.
  - Consecutive same-style heading line merging and configurable level-jump self-correction (`H1 → H4` → `H1 → H2`).
  - False-positive filtering for dates, page numbers, table cells, figure/table captions, URLs, monospace code, bullets, and running headers/footers.
- **Boilerplate cleaning**: removes repeated headers/footers (>50% pages in matching y-zone), page numbers (`Page X of Y`), watermarks, repeated confidentiality/disclaimer lines; repairs line-break hyphenation, ligatures (`ﬁ`, `ﬂ`, `ﬀ`, `ﬃ`, `ﬄ`), and Unicode normalization (`NFKC`).
- **Rich content types**: `paragraph`, nested ordered/unordered `list`, `table` (PyMuPDF primary + `pdfplumber` fallback, header detection, merged-cell normalization, optional CSV), `code` (monospace font), `image` (PNG export with bbox), `figure_caption`, `footnote`, `quote` (indented), `link` (URI and internal page links attached to spanned text).
- **Layout & edge-case resilience**: multi-column and RTL-aware reading order, rotated/mixed-orientation pages, page-by-page streaming for huge PDFs, encrypted PDFs (`--password`), scanned image-only PDFs (`{"error": "no_text_layer"}` moved to `failed/`), per-file timeouts, multiprocessing (`--workers N`), SHA-256 caching (`--skip-existing` / `--force`), `--watch` mode, and JSON Schema validation (`src/output_schema.json`).

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Or using Docker:

```bash
docker build -t pdftojson .
docker run --rm -v "$PWD/input:/app/input" -v "$PWD/output:/app/output" pdftojson --input input --output output
```

## Folder Contract

```text
project/
├── input/            drop PDFs here (recursive, mirrors subfolders)
├── output/
│   ├── json/         <name>.json per PDF
│   ├── jsonl/        optional <name>.jsonl (--format jsonl|all)
│   ├── markdown/     optional <name>.md (--format md|all)
│   ├── images/       <name>/page{n}_img{k}.png
│   ├── tables_csv/   optional per-table CSVs (--extract-tables-csv)
│   ├── debug/        font-size histograms + heading scores (--debug)
│   └── index.json    manifest of all processed files
├── processed/        successful PDFs moved here (--move-processed)
├── failed/           bad PDFs moved here with <name>.error.json
├── logs/             run.log (rotating)
├── cache/            file-hash cache for incremental runs
├── src/
├── tests/
├── scripts/
├── config.yaml
├── requirements.txt
└── Dockerfile
```

## CLI Usage

```bash
python src/main.py --input input --output output
```

Common flags:
- `--config config.yaml` — YAML configuration file
- `--workers N` — parallel worker processes
- `--format json|jsonl|md|all` — output format(s)
- `--max-depth 3..6` — max heading levels (default `3`)
- `--pages 1-10,15` — 1-indexed page filter
- `--password TEXT` — unlock encrypted PDFs
- `--flat` — flat heading array instead of nested tree
- `--no-content` — extract headings only
- `--extract-images` / `--extract-tables-csv` — extract PNGs / CSV tables
- `--move-processed` — move successful PDFs into `processed/`
- `--skip-existing` / `--force` — SHA-256 + options cache control
- `--watch` — poll `input/` for newly dropped PDFs
- `--dry-run` — preview actions without writing files
- `--debug`, `--verbose`, `--quiet`

Exit codes: `0` = all succeeded/skipped, `1` = partial or per-file failures, `2` = fatal configuration/CLI error.

## Heuristics & Config Tuning

All weights, penalties, and thresholds live in `config.yaml`:

- **Too many false-positive headings?** Raise `heading.confidence_threshold` (e.g., `0.55` → `0.65`) or increase `heading.penalties.trailing_period`.
- **Missing smaller bold subheadings?** Lower `heading.confidence_threshold` slightly (e.g., `0.50`) or increase `heading.weights.bold`.
- **Over-eager header/footer stripping?** Raise `cleaning.repeated_header_footer_min_ratio` (default `0.50`) or narrow `header_zone_ratio` / `footer_zone_ratio`.
- **Multi-column mis-ordering?** Tune `content.column_gap_min_pt` (default `18.0` pt) or set `content.detect_columns: false` for single-column documents with wide margins.
- **Slow table fallback?** Set `content.table_fallback_pdfplumber: false` if only PyMuPDF table detection is desired.

## Known Limitations

- **No OCR**: Scanned/image-only PDFs contain no text layer and intentionally fail with `{"error": "no_text_layer"}` into `failed/`.
- **Borderless / irregular tables**: Tables without grid lines or consistent visual alignment may be extracted as paragraphs or lists when neither PyMuPDF nor `pdfplumber` detects cell boundaries.
- **Complex multi-page tables**: Tables spanning across a page break are emitted as separate table objects per page rather than stitched across pages.
- **Visual reading order on complex magazines**: Non-rectangular magazine/poster layouts with overlapping floating callouts or rotated text boxes can produce approximate ordering.
- **Purely unstyled body-text headings**: Headings that share the exact same font size, weight, family, color, alignment, and lack numbering/spacing cues cannot be reliably distinguished from body text by rule-based heuristics alone.

## Testing & Benchmark

```bash
pytest -v
python scripts/benchmark.py
```
