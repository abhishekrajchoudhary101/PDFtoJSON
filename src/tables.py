"""Table extraction using PyMuPDF primary detector with pdfplumber fallback."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz

from src.cleaner import clean_text
from src.config import ContentConfig

_NUMERIC_CELL_RE = re.compile(r"^[+-]?[$€£¥]?\d[\d,.\s/%]*$")


@dataclass
class ExtractedTable:
    """Normalized table with detected header, uniform rows, bbox, and optional CSV path."""

    page: int
    bbox: tuple[float, float, float, float]
    header: list[str]
    rows: list[list[str]]
    csv_path: str | None = None
    source: str = "pymupdf"


def _normalize_cell(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r\n", "\n").replace("\r", "\n")
    # Join intra-cell line breaks cleanly.
    lines = [clean_text(part) for part in text.split("\n")]
    return " ".join(part for part in lines if part).strip()


def _normalize_grid(raw_rows: list[list[Any]]) -> list[list[str]]:
    """Handle merged/None cells and ensure rectangular dimensions."""
    if not raw_rows:
        return []
    max_cols = max((len(r) for r in raw_rows if r), default=0)
    if max_cols == 0:
        return []

    grid: list[list[str]] = []
    for r_idx, raw_row in enumerate(raw_rows):
        padded = list(raw_row) + [None] * (max_cols - len(raw_row))
        norm_row: list[str] = []
        for c_idx, cell in enumerate(padded):
            if cell is None:
                # Propagate merged header spans horizontally, or vertical spans downwards if non-empty.
                if r_idx == 0 and c_idx > 0 and norm_row[c_idx - 1]:
                    norm_row.append(norm_row[c_idx - 1])
                elif c_idx > 0 and norm_row[c_idx - 1] and r_idx > 0 and padded[c_idx - 1] is not None:
                    # Only propagate horizontally when adjacent non-null exists and vertical is empty.
                    norm_row.append("")
                else:
                    norm_row.append("")
            else:
                norm_row.append(_normalize_cell(cell))
        if any(cell != "" for cell in norm_row):
            grid.append(norm_row)

    if not grid:
        return []

    # Drop columns that are completely empty across every row.
    keep_cols = [
        col_idx
        for col_idx in range(max_cols)
        if any(row[col_idx] != "" for row in grid)
    ]
    if not keep_cols:
        return []
    return [[row[c] for c in keep_cols] for row in grid]


def _is_numeric_like(cell: str) -> bool:
    if not cell:
        return False
    return bool(_NUMERIC_CELL_RE.match(cell.strip()))


def _row_has_bold_text(page: fitz.Page, bbox: tuple[float, float, float, float]) -> bool:
    """Check whether text spans inside a header candidate region are predominantly bold."""
    try:
        rect = fitz.Rect(*bbox)
        blocks = page.get_text("dict", clip=rect).get("blocks", [])
    except Exception:
        return False
    bold_chars = 0
    total_chars = 0
    for blk in blocks:
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                if not txt:
                    continue
                total_chars += len(txt)
                font_name = str(span.get("font", "")).lower()
                flags = int(span.get("flags", 0))
                if (flags & 16) or any(tok in font_name for tok in ("bold", "black", "heavy", "demi")):
                    bold_chars += len(txt)
    return total_chars > 0 and (bold_chars / total_chars) >= 0.5


def _split_header_and_rows(
    page: fitz.Page,
    table_bbox: tuple[float, float, float, float],
    grid: list[list[str]],
    header_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[list[str], list[list[str]]]:
    """Separate header row from body rows using content and styling cues."""
    if len(grid) < 2:
        return [], grid

    first_row = grid[0]
    body_rows = grid[1:]
    non_empty_first = [c for c in first_row if c]
    if not non_empty_first:
        return [], body_rows

    first_numeric_ratio = sum(1 for c in non_empty_first if _is_numeric_like(c)) / len(
        non_empty_first
    )
    body_cells = [c for row in body_rows for c in row if c]
    body_numeric_ratio = (
        sum(1 for c in body_cells if _is_numeric_like(c)) / len(body_cells)
        if body_cells
        else 0.0
    )

    if header_bbox is None:
        x0, y0, x1, y1 = table_bbox
        est_row_h = (y1 - y0) / max(len(grid), 1)
        header_bbox = (x0, y0, x1, min(y1, y0 + est_row_h * 1.2))

    first_is_bold = _row_has_bold_text(page, header_bbox)

    # First row is header if it is bold, or text-heavy compared to numeric body,
    # or consists mostly of non-numeric distinct column labels.
    has_header = (
        first_is_bold
        or (first_numeric_ratio <= 0.25 and body_numeric_ratio > 0.25)
        or (first_numeric_ratio == 0.0 and len(set(non_empty_first)) == len(non_empty_first))
    )
    if has_header:
        return first_row, body_rows
    return [], grid


def _extract_with_pymupdf(
    page: fitz.Page,
    page_num: int,
    config: ContentConfig,
) -> list[ExtractedTable]:
    results: list[ExtractedTable] = []
    try:
        finder = page.find_tables()
        raw_tables = getattr(finder, "tables", None) or []
    except Exception:
        return results

    for tbl in raw_tables:
        try:
            raw_grid = tbl.extract()
        except Exception:
            continue
        grid = _normalize_grid(raw_grid)
        if len(grid) < config.table_min_rows:
            continue
        if max((len(r) for r in grid), default=0) < config.table_min_cols:
            continue

        raw_bbox = tuple(float(v) for v in tbl.bbox)
        header_bbox: tuple[float, float, float, float] | None = None
        if getattr(tbl, "header", None) is not None and getattr(tbl.header, "bbox", None):
            hb = tbl.header.bbox
            header_bbox = (float(hb[0]), float(hb[1]), float(hb[2]), float(hb[3]))
        header, rows = _split_header_and_rows(page, raw_bbox, grid, header_bbox=header_bbox)
        if not rows and not header:
            continue
        results.append(
            ExtractedTable(
                page=page_num,
                bbox=raw_bbox,
                header=header,
                rows=rows,
                source="pymupdf",
            )
        )
    return results


def page_has_table_cues(page: fitz.Page) -> bool:
    """Cheap pre-check before invoking pdfplumber fallback on a page."""
    try:
        drawings = page.get_drawings() or []
        if len(drawings) >= 4:
            return True
        total_segments = sum(len(d.get("items", [])) for d in drawings)
        if total_segments >= 4:
            return True
    except Exception:
        pass
    return False


def _extract_with_pdfplumber(
    plumber_page: Any,
    fitz_page: fitz.Page,
    page_num: int,
    config: ContentConfig,
) -> list[ExtractedTable]:
    results: list[ExtractedTable] = []
    try:
        tables = plumber_page.find_tables() or []
        if not tables and page_has_table_cues(fitz_page):
            tables = plumber_page.find_tables(
                table_settings={"vertical_strategy": "lines", "horizontal_strategy": "text"}
            ) or []
    except Exception:
        return results

    for tbl in tables:
        try:
            raw_grid = tbl.extract()
        except Exception:
            continue
        grid = _normalize_grid(raw_grid)
        if len(grid) < config.table_min_rows:
            continue
        if max((len(r) for r in grid), default=0) < config.table_min_cols:
            continue

        tb = tuple(float(v) for v in tbl.bbox)
        header, rows = _split_header_and_rows(fitz_page, tb, grid)
        results.append(
            ExtractedTable(
                page=page_num,
                bbox=tb,
                header=header,
                rows=rows,
                source="pdfplumber",
            )
        )
    return results


def export_table_csv(
    table: ExtractedTable,
    table_index: int,
    output_dir: Path,
    rel_doc_stem: Path,
) -> str:
    """Write a table to output/tables_csv/<doc>/page{n}_table{k}.csv and return relative path."""
    rel_path = Path("tables_csv") / rel_doc_stem / f"page{table.page}_table{table_index}.csv"
    abs_path = output_dir / rel_path
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    with abs_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if table.header:
            writer.writerow(table.header)
        writer.writerows(table.rows)
    posix_rel = rel_path.as_posix()
    table.csv_path = posix_rel
    return posix_rel


def extract_page_tables(
    fitz_page: fitz.Page,
    page_num: int,
    *,
    config: ContentConfig,
    plumber_page: Any | None = None,
    output_dir: Path | None = None,
    rel_doc_stem: Path | None = None,
    export_csv: bool = False,
) -> list[ExtractedTable]:
    """Extract tables from a page using PyMuPDF first and pdfplumber fallback."""
    tables = _extract_with_pymupdf(fitz_page, page_num, config)
    if not tables and config.table_fallback_pdfplumber and plumber_page is not None:
        tables = _extract_with_pdfplumber(plumber_page, fitz_page, page_num, config)

    tables.sort(key=lambda t: (t.bbox[1], t.bbox[0]))
    if export_csv and output_dir is not None and rel_doc_stem is not None:
        for idx, tbl in enumerate(tables, start=1):
            export_table_csv(tbl, idx, output_dir, rel_doc_stem)
    return tables


def table_to_content_dict(table: ExtractedTable) -> dict[str, Any]:
    """Convert ExtractedTable into a schema-compliant content dictionary."""
    payload: dict[str, Any] = {
        "type": "table",
        "header": table.header,
        "rows": table.rows,
        "page": table.page,
        "bbox": [round(v, 2) for v in table.bbox],
    }
    if table.csv_path:
        payload["csv_path"] = table.csv_path
    return payload
