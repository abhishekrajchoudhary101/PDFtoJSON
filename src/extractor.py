"""Streaming page-by-page PDF extraction pipeline and content classifier."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import fitz

from src.cleaner import NoiseDetector, PageLineStub, clean_text, dehyphenate_lines
from src.config import AppConfig, ContentConfig
from src.heading_detector import (
    DetectedHeading,
    HeadingDebugReport,
    LineRecord,
    assign_column_reading_keys,
    detect_headings_from_bookmarks,
    detect_headings_heuristic,
    extract_page_lines,
    is_rtl_dominant,
)
from src.hierarchy import build_document_structure
from src.images import extract_page_images, image_to_content_dict
from src.links import PageLink, extract_page_links, match_links_to_spans
from src.tables import ExtractedTable, extract_page_tables, page_has_table_cues, table_to_content_dict


class ExtractionError(RuntimeError):
    """Typed pipeline error carrying machine-readable error code."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        super().__init__(message)


class NoTextLayerError(ExtractionError):
    """Raised when a PDF contains pages but zero extractable text."""

    def __init__(self, message: str = "PDF contains no extractable text layer.") -> None:
        super().__init__("no_text_layer", message)


class EncryptedPDFError(ExtractionError):
    """Raised when a PDF cannot be decrypted with the supplied password."""

    def __init__(self, message: str = "PDF is encrypted and password failed or missing.") -> None:
        super().__init__("encrypted_pdf", message)


class CorruptedPDFError(ExtractionError):
    """Raised when a PDF cannot be opened or parsed."""

    def __init__(self, message: str = "PDF file is corrupted or unreadable.") -> None:
        super().__init__("corrupted_pdf", message)


class EmptyPDFError(ExtractionError):
    """Raised when a PDF has zero pages or all filtered pages are empty."""

    def __init__(self, message: str = "PDF contains no pages.") -> None:
        super().__init__("empty_pdf", message)


_CAPTION_RE = re.compile(
    r"^(?:figure|fig\.?|table|chart|diagram|graph|image|listing|exhibit)\s+"
    r"(?:\d+(?:[.:]\d+)*|[ivxlcdm]+)\s*(?:[:.\-–—]|$|\s+[A-Za-z])",
    re.IGNORECASE,
)
_FOOTNOTE_PREFIX_RE = re.compile(r"^(\d{1,3}|[*†‡§¶])(?:[.)]|\s+)\s*(\S.*)$")
_UNORDERED_LIST_RE = re.compile(r"^\s*([•·∙‣◦▪▫●○■□▸▹►\-–—*])\s+(\S.*)$")
_ORDERED_LIST_RE = re.compile(
    r"^\s*(?:(\d{1,3})[.)]|\((\d{1,3})\)|([a-zA-Z])[.)]|\(([a-zA-Z])\))\s+(\S.*)$"
)
_STANDALONE_URL_RE = re.compile(r"^(?:https?://\S+|www\.\S+)$", re.IGNORECASE)
_PDF_DATE_RE = re.compile(
    r"^D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(Z|[+-]\d{2}'?\d{2}'?)?"
)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest using bounded memory chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def format_pdf_date(raw: str | None) -> str:
    """Convert PDF date string (D:YYYYMMDDHHmmSS...) into ISO-like representation."""
    if not raw:
        return ""
    cleaned = clean_text(raw)
    m = _PDF_DATE_RE.match(cleaned)
    if not m:
        return cleaned
    year, month, day, hour, minute, sec, _tz = m.groups()
    month = month or "01"
    day = day or "01"
    if hour and minute and sec:
        return f"{year}-{month}-{day}T{hour}:{minute}:{sec}"
    return f"{year}-{month}-{day}"


def _parse_list_marker(text: str) -> tuple[bool, str, str] | None:
    """Return (ordered, marker, body_text) if line begins with a list marker."""
    m_unord = _UNORDERED_LIST_RE.match(text)
    if m_unord:
        return False, m_unord.group(1), m_unord.group(2).strip()
    m_ord = _ORDERED_LIST_RE.match(text)
    if m_ord:
        marker = m_ord.group(1) or m_ord.group(2) or m_ord.group(3) or m_ord.group(4) or ""
        body = m_ord.group(5).strip()
        # Avoid false match on years like "2025. Revenue increased..."
        if marker.isdigit() and int(marker) > 100:
            return None
        return True, marker, body
    return None


@dataclass
class _ContentSlot:
    page: int
    sort_key: tuple[int, int, float, float]
    payload: dict[str, Any]


@dataclass
class _HeadingSlot:
    heading: DetectedHeading
    sort_key: tuple[int, int, float, float]


@dataclass
class ExtractionResult:
    """Complete extraction output including document payload and optional debug data."""

    document: dict[str, Any]
    debug_info: dict[str, Any]


def _classify_line_kind(
    ln: LineRecord,
    *,
    body_size: float,
    column_left_x: float,
    content_cfg: ContentConfig,
    page_links: list[PageLink],
) -> str:
    """Determine semantic content category for a non-heading, non-noise line."""
    txt = ln.text.strip()
    if ln.mono:
        return "code"
    if _CAPTION_RE.match(txt):
        return "figure_caption"

    in_bottom_zone = ln.bbox[1] >= ln.page_height * (1.0 - content_cfg.footnote_bottom_zone_ratio)
    if in_bottom_zone and (
        ln.dominant_size <= body_size * content_cfg.footnote_max_size_ratio
        or (_FOOTNOTE_PREFIX_RE.match(txt) and ln.dominant_size <= body_size * 0.95)
    ):
        return "footnote"

    if _parse_list_marker(txt) is not None:
        return "list"

    if _STANDALONE_URL_RE.match(txt):
        return "link"

    # Check if entire single line is covered by one PDF link annotation.
    if len(txt.split()) <= 10 and page_links:
        spans_dicts = [{"text": sp.text, "bbox": sp.bbox} for sp in ln.spans]
        matched = match_links_to_spans(spans_dicts, page_links, min_overlap_ratio=0.6)
        if len(matched) == 1 and len(matched[0]["text"]) >= len(txt) * 0.85:
            return "link"

    line_w = ln.bbox[2] - ln.bbox[0]
    page_mid = ln.page_width * 0.5
    line_mid = (ln.bbox[0] + ln.bbox[2]) * 0.5
    left_margin_gap = ln.bbox[0]
    right_margin_gap = ln.page_width - ln.bbox[2]
    is_centered = (
        abs(line_mid - page_mid) <= ln.page_width * 0.08
        and abs(left_margin_gap - right_margin_gap) <= ln.page_width * 0.08
        and line_w < ln.page_width * 0.72
    )
    if txt.startswith(">") or (
        not is_centered and (ln.bbox[0] - column_left_x) >= content_cfg.quote_indent_min_pt
    ):
        return "quote"

    return "paragraph"


def _spans_for_lines(lines: list[LineRecord]) -> list[dict[str, Any]]:
    return [
        {"text": sp.text, "bbox": sp.bbox}
        for ln in lines
        for sp in ln.spans
    ]


def _build_nested_list_block(
    list_lines: list[tuple[LineRecord, tuple[int, int, float, float]]],
    ordered: bool,
    page_num: int,
    page_links: list[PageLink],
    dehyphenate: bool,
) -> dict[str, Any]:
    """Build a possibly nested list block from consecutive list/continuation lines."""
    raw_entries: list[dict[str, Any]] = []
    for ln, _skey in list_lines:
        parsed = _parse_list_marker(ln.text)
        if parsed is not None:
            _ord, marker, body = parsed
            raw_entries.append(
                {
                    "indent": ln.bbox[0],
                    "marker": marker,
                    "lines": [body],
                    "spans": [{"text": sp.text, "bbox": sp.bbox} for sp in ln.spans],
                    "bbox": ln.bbox,
                }
            )
        elif raw_entries:
            raw_entries[-1]["lines"].append(ln.text.strip())
            raw_entries[-1]["spans"].extend(
                {"text": sp.text, "bbox": sp.bbox} for sp in ln.spans
            )
            b0 = raw_entries[-1]["bbox"]
            b1 = ln.bbox
            raw_entries[-1]["bbox"] = (
                min(b0[0], b1[0]),
                min(b0[1], b1[1]),
                max(b0[2], b1[2]),
                max(b0[3], b1[3]),
            )

    # Convert indent hierarchy into nested nodes when indented > 10pt relative to parent.
    root_items: list[dict[str, Any]] = []
    stack: list[tuple[float, dict[str, Any]]] = []
    for entry in raw_entries:
        text = dehyphenate_lines(entry["lines"], enabled=dehyphenate)
        links = match_links_to_spans(entry["spans"], page_links)
        node: dict[str, Any] = {"text": text}
        if links:
            node["links"] = links

        indent = float(entry["indent"])
        while stack and indent < stack[-1][0] + 10.0:
            # Pop until we find an ancestor clearly less indented, or sibling at same level.
            if abs(indent - stack[-1][0]) < 10.0:
                stack.pop()
                break
            stack.pop()

        if stack:
            parent = stack[-1][1]
            parent.setdefault("children", []).append(node)
        else:
            root_items.append(node)
        stack.append((indent, node))

    def _simplify(nodes: list[dict[str, Any]]) -> list[Any]:
        simplified: list[Any] = []
        for n in nodes:
            if "children" in n:
                n["children"] = _simplify(n["children"])
                simplified.append(n)
            elif "links" in n:
                simplified.append(n)
            else:
                simplified.append(n["text"])
        return simplified

    all_bboxes = [ln.bbox for ln, _ in list_lines]
    block_bbox = [
        round(min(b[0] for b in all_bboxes), 2),
        round(min(b[1] for b in all_bboxes), 2),
        round(max(b[2] for b in all_bboxes), 2),
        round(max(b[3] for b in all_bboxes), 2),
    ]
    return {
        "type": "list",
        "ordered": ordered,
        "items": _simplify(root_items),
        "page": page_num,
        "bbox": block_bbox,
    }


def _group_page_text_content(
    lines: list[LineRecord],
    page_num: int,
    *,
    body_size: float,
    excluded_line_indices: set[tuple[int, int]],
    page_links: list[PageLink],
    content_cfg: ContentConfig,
    dehyphenate: bool,
) -> list[_ContentSlot]:
    """Group remaining page lines into typed content blocks in reading order."""
    active_lines = [
        ln
        for ln in lines
        if not ln.noise_reason
        and not ln.in_table
        and (ln.page_num, ln.line_index) not in excluded_line_indices
    ]
    if not active_lines:
        return []

    page_w = active_lines[0].page_width
    rtl = is_rtl_dominant([ln.text for ln in active_lines])
    sort_keys = assign_column_reading_keys(
        [ln.bbox for ln in active_lines], page_w, content_cfg, rtl=rtl
    )

    # Estimate base left margin per (band, col_ord) for quote indentation detection.
    col_left_margins: dict[tuple[int, int], float] = {}
    for ln, skey in zip(active_lines, sort_keys):
        col_key = (skey[0], skey[1])
        if _parse_list_marker(ln.text) is None and not ln.mono:
            prev_min = col_left_margins.get(col_key)
            if prev_min is None or ln.bbox[0] < prev_min:
                col_left_margins[col_key] = ln.bbox[0]

    slots: list[_ContentSlot] = []
    idx = 0
    total = len(active_lines)

    while idx < total:
        ln = active_lines[idx]
        skey = sort_keys[idx]
        col_key = (skey[0], skey[1])
        left_margin = col_left_margins.get(col_key, ln.bbox[0])
        kind = _classify_line_kind(
            ln,
            body_size=body_size,
            column_left_x=left_margin,
            content_cfg=content_cfg,
            page_links=page_links,
        )

        if kind == "list":
            parsed_first = _parse_list_marker(ln.text)
            ordered = parsed_first[0] if parsed_first else False
            list_group: list[tuple[LineRecord, tuple[int, int, float, float]]] = [(ln, skey)]
            j = idx + 1
            while j < total:
                nxt = active_lines[j]
                nxt_skey = sort_keys[j]
                if (nxt_skey[0], nxt_skey[1]) != col_key:
                    break
                nxt_parsed = _parse_list_marker(nxt.text)
                line_h = max(list_group[-1][0].bbox[3] - list_group[-1][0].bbox[1], body_size)
                v_gap = nxt.bbox[1] - list_group[-1][0].bbox[3]
                if nxt_parsed is not None:
                    # Keep in same list block if same ordered/unordered type (or nested child).
                    if nxt_parsed[0] == ordered or nxt.bbox[0] >= ln.bbox[0] + 10.0:
                        if v_gap <= line_h * 2.5:
                            list_group.append((nxt, nxt_skey))
                            j += 1
                            continue
                    break
                # Wrapped continuation line of active list item.
                nxt_kind = _classify_line_kind(
                    nxt,
                    body_size=body_size,
                    column_left_x=left_margin,
                    content_cfg=content_cfg,
                    page_links=page_links,
                )
                if (
                    nxt_kind in ("paragraph", "quote")
                    and v_gap <= line_h * 1.15
                    and nxt.bbox[0] >= ln.bbox[0] - 4.0
                ):
                    list_group.append((nxt, nxt_skey))
                    j += 1
                    continue
                break

            slots.append(
                _ContentSlot(
                    page=page_num,
                    sort_key=skey,
                    payload=_build_nested_list_block(
                        list_group, ordered, page_num, page_links, dehyphenate
                    ),
                )
            )
            idx = j
            continue

        if kind == "link":
            spans_dicts = _spans_for_lines([ln])
            matched = match_links_to_spans(spans_dicts, page_links, min_overlap_ratio=0.35)
            link_payload: dict[str, Any]
            if matched:
                first_l = matched[0]
                link_payload = {
                    "type": "link",
                    "text": ln.text.strip(),
                    "kind": first_l["kind"],
                    "page": page_num,
                    "bbox": [round(v, 2) for v in ln.bbox],
                }
                if "uri" in first_l:
                    link_payload["uri"] = first_l["uri"]
                if "target_page" in first_l:
                    link_payload["target_page"] = first_l["target_page"]
            else:
                url = ln.text.strip()
                if url.lower().startswith("www."):
                    url = "https://" + url
                link_payload = {
                    "type": "link",
                    "text": ln.text.strip(),
                    "kind": "uri",
                    "uri": url,
                    "page": page_num,
                    "bbox": [round(v, 2) for v in ln.bbox],
                }
            slots.append(_ContentSlot(page=page_num, sort_key=skey, payload=link_payload))
            idx += 1
            continue

        # Merge contiguous lines of matching block kind (code, quote, figure_caption, footnote, paragraph).
        group_lines = [ln]
        j = idx + 1
        while j < total:
            nxt = active_lines[j]
            nxt_skey = sort_keys[j]
            if (nxt_skey[0], nxt_skey[1]) != col_key:
                break
            prev = group_lines[-1]
            line_h = max(prev.bbox[3] - prev.bbox[1], prev.dominant_size, 8.0)
            v_gap = nxt.bbox[1] - prev.bbox[3]
            max_gap = line_h * (2.2 if kind == "code" else 1.55)
            if v_gap > max_gap or v_gap < -line_h * 0.5:
                break
            nxt_kind = _classify_line_kind(
                nxt,
                body_size=body_size,
                column_left_x=left_margin,
                content_cfg=content_cfg,
                page_links=page_links,
            )
            # Footnotes start a new footnote item when a new footnote marker appears.
            if kind == "footnote" and _FOOTNOTE_PREFIX_RE.match(nxt.text.strip()):
                break
            # Figure captions don't swallow a new caption.
            if kind == "figure_caption" and _CAPTION_RE.match(nxt.text.strip()):
                break
            if nxt_kind == kind or (
                kind == "figure_caption" and nxt_kind == "paragraph" and v_gap <= line_h * 1.35
            ):
                group_lines.append(nxt)
                j += 1
            else:
                break

        bbox = [
            round(min(g.bbox[0] for g in group_lines), 2),
            round(min(g.bbox[1] for g in group_lines), 2),
            round(max(g.bbox[2] for g in group_lines), 2),
            round(max(g.bbox[3] for g in group_lines), 2),
        ]
        spans_dicts = _spans_for_lines(group_lines)
        links = match_links_to_spans(spans_dicts, page_links)

        if kind == "code":
            min_x = min(g.bbox[0] for g in group_lines)
            char_w = max(group_lines[0].dominant_size * 0.55, 4.0)
            code_lines: list[str] = []
            for g in group_lines:
                indent_spaces = max(0, int(round((g.bbox[0] - min_x) / char_w)))
                raw_line = "".join(sp.text for sp in g.spans).rstrip()
                code_lines.append((" " * indent_spaces) + raw_line.lstrip())
            payload: dict[str, Any] = {
                "type": "code",
                "text": "\n".join(code_lines),
                "page": page_num,
                "bbox": bbox,
            }
        elif kind == "footnote":
            joined = dehyphenate_lines([g.text for g in group_lines], enabled=dehyphenate)
            m_fn = _FOOTNOTE_PREFIX_RE.match(joined)
            payload = {
                "type": "footnote",
                "text": m_fn.group(2).strip() if m_fn else joined,
                "page": page_num,
                "bbox": bbox,
            }
            if m_fn:
                payload["marker"] = m_fn.group(1)
            if links:
                payload["links"] = links
        elif kind == "quote":
            stripped_lines = [g.text.lstrip("> ").strip() for g in group_lines]
            payload = {
                "type": "quote",
                "text": dehyphenate_lines(stripped_lines, enabled=dehyphenate),
                "page": page_num,
                "bbox": bbox,
            }
            if links:
                payload["links"] = links
        elif kind == "figure_caption":
            payload = {
                "type": "figure_caption",
                "text": dehyphenate_lines([g.text for g in group_lines], enabled=dehyphenate),
                "page": page_num,
                "bbox": bbox,
            }
            if links:
                payload["links"] = links
        else:
            payload = {
                "type": "paragraph",
                "text": dehyphenate_lines([g.text for g in group_lines], enabled=dehyphenate),
                "page": page_num,
                "bbox": bbox,
            }
            if links:
                payload["links"] = links

        slots.append(_ContentSlot(page=page_num, sort_key=skey, payload=payload))
        idx = j

    return slots


def extract_pdf(
    pdf_path: Path,
    *,
    rel_source: Path,
    output_dir: Path,
    cfg: AppConfig,
    pages_filter: set[int] | None = None,
    password: str | None = None,
    deadline_monotonic: float | None = None,
) -> ExtractionResult:
    """Run full deterministic extraction on a single PDF and return schema-valid payload."""
    t_start = time.perf_counter()
    warnings: list[str] = []

    if not pdf_path.exists() or not pdf_path.is_file():
        raise CorruptedPDFError(f"PDF file does not exist: {pdf_path}")

    file_size = pdf_path.stat().st_size
    if file_size == 0:
        raise EmptyPDFError("PDF file is 0 bytes.")

    sha256 = compute_sha256(pdf_path)

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise CorruptedPDFError(f"Failed to open PDF: {exc}") from exc

    plumber_doc: Any | None = None
    try:
        if doc.needs_pass:
            authed = bool(doc.authenticate(""))
            if not authed and password is not None:
                authed = bool(doc.authenticate(password))
            if not authed:
                raise EncryptedPDFError("PDF is encrypted and could not be decrypted.")

        total_pages = int(doc.page_count)
        if total_pages <= 0:
            raise EmptyPDFError("PDF contains zero pages.")

        selected_pages = [
            p
            for p in range(1, total_pages + 1)
            if pages_filter is None or p in pages_filter
        ]
        if not selected_pages:
            raise EmptyPDFError("No pages match the requested --pages filter.")

        raw_meta = doc.metadata or {}
        pdf_version = clean_text(str(raw_meta.get("format", "")))
        metadata: dict[str, Any] = {
            "author": clean_text(str(raw_meta.get("author", "") or "")),
            "subject": clean_text(str(raw_meta.get("subject", "") or "")),
            "created": format_pdf_date(raw_meta.get("creationDate")),
            "page_count": total_pages,
            "pdf_version": pdf_version or "PDF",
            "file_size": file_size,
        }
        meta_title = clean_text(str(raw_meta.get("title", "") or ""))

        rel_doc_stem = rel_source.with_suffix("")
        page_lines: dict[int, list[LineRecord]] = {}
        page_tables: dict[int, list[ExtractedTable]] = {}
        page_images: dict[int, list[dict[str, Any]]] = {}
        page_links: dict[int, list[PageLink]] = {}
        page_dims: dict[int, tuple[float, float]] = {}
        noise_stubs: list[PageLineStub] = []
        total_extractable_chars = 0

        # Stream page by page to bound memory on large PDFs.
        for idx_in_batch, page_num in enumerate(selected_pages, start=1):
            if deadline_monotonic is not None and time.monotonic() > deadline_monotonic:
                raise ExtractionError("timeout", f"Timed out while extracting page {page_num}.")

            page = doc[page_num - 1]
            page_dims[page_num] = (float(page.rect.width), float(page.rect.height))
            raw_text = page.get_text("text") or ""
            total_extractable_chars += len("".join(raw_text.split()))

            # Lazy pdfplumber opener only if PyMuPDF finds no tables and fallback is enabled.
            tables_on_page = extract_page_tables(
                page,
                page_num,
                config=cfg.content,
                plumber_page=None,
                output_dir=output_dir,
                rel_doc_stem=rel_doc_stem,
                export_csv=cfg.processing.extract_tables_csv and not cfg.processing.no_content,
            )
            if (
                not tables_on_page
                and cfg.content.table_fallback_pdfplumber
                and not cfg.processing.no_content
            ):
                # Trigger pdfplumber fallback only if page has table-like vector lines.
                if page_has_table_cues(page):
                    if plumber_doc is None:
                        import pdfplumber

                        plumber_doc = pdfplumber.open(str(pdf_path), password=password or "")
                    if 0 <= (page_num - 1) < len(plumber_doc.pages):
                        tables_on_page = extract_page_tables(
                            page,
                            page_num,
                            config=cfg.content,
                            plumber_page=plumber_doc.pages[page_num - 1],
                            output_dir=output_dir,
                            rel_doc_stem=rel_doc_stem,
                            export_csv=cfg.processing.extract_tables_csv,
                        )

            page_tables[page_num] = tables_on_page
            table_bboxes = [t.bbox for t in tables_on_page]

            if cfg.processing.extract_images and not cfg.processing.no_content:
                imgs = extract_page_images(
                    doc,
                    page,
                    page_num,
                    output_dir=output_dir,
                    rel_doc_stem=rel_doc_stem,
                    config=cfg.content,
                    extract_files=True,
                    warnings=warnings,
                )
                page_images[page_num] = [image_to_content_dict(im) for im in imgs]
            else:
                page_images[page_num] = []

            page_links[page_num] = extract_page_links(page)
            lines = extract_page_lines(
                page,
                page_num,
                cfg.content,
                table_bboxes=table_bboxes,
            )
            page_lines[page_num] = lines

            for ln in lines:
                is_diag = any(sp.is_diagonal for sp in ln.spans)
                # Detect faint/watermark color (RGB high luminance).
                rgb = ln.dominant_color
                r = (rgb >> 16) & 0xFF
                g = (rgb >> 8) & 0xFF
                b = rgb & 0xFF
                luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                noise_stubs.append(
                    PageLineStub(
                        page_num=page_num,
                        line_index=ln.line_index,
                        text=ln.text,
                        bbox=ln.bbox,
                        page_width=ln.page_width,
                        page_height=ln.page_height,
                        is_diagonal=is_diag,
                        is_light_color=(luminance >= 0.78),
                    )
                )

            page = None
            if idx_in_batch % 50 == 0:
                try:
                    fitz.TOOLS.store_shrink(100)
                except Exception:
                    pass

        if total_extractable_chars == 0:
            raise NoTextLayerError(
                "PDF contains no extractable text layer (scanned document; OCR disabled)."
            )

        # Cross-page header/footer/page-number/watermark/disclaimer removal.
        noise_detector = NoiseDetector(cfg.cleaning)
        noise_map = noise_detector.detect_noise(noise_stubs, total_pages=len(selected_pages))
        for pnum, lines in page_lines.items():
            for ln in lines:
                reason = noise_map.get((pnum, ln.line_index))
                if reason:
                    ln.noise_reason = reason

        # Heading detection: bookmarks first, heuristic fallback second.
        headings: list[DetectedHeading] = []
        debug_report: HeadingDebugReport | None = None

        if cfg.heading.prefer_bookmarks:
            bm_result = detect_headings_from_bookmarks(
                doc, page_lines, pages_filter, cfg.processing.max_depth
            )
            if bm_result is not None:
                headings, debug_report = bm_result

        if not headings:
            headings, debug_report = detect_headings_heuristic(
                page_lines, cfg.heading, cfg.processing.max_depth
            )

        # Attach hyperlinks covering detected headings.
        line_lookup: dict[tuple[int, int], LineRecord] = {
            (pnum, ln.line_index): ln
            for pnum, lines in page_lines.items()
            for ln in lines
        }
        excluded_line_indices: set[tuple[int, int]] = set()
        for h in headings:
            excluded_line_indices.update(h.line_indices)
            h_spans = [
                {"text": sp.text, "bbox": sp.bbox}
                for key in h.line_indices
                if key in line_lookup
                for sp in line_lookup[key].spans
            ]
            if h_spans:
                h.links = match_links_to_spans(h_spans, page_links.get(h.page, []))

        body_size = debug_report.body_size if debug_report and debug_report.body_size > 0 else 11.0
        if body_size <= 0.0:
            body_size = 11.0

        # Build unified reading-order stream of headings and content blocks per page.
        headings_by_page: dict[int, list[DetectedHeading]] = {}
        for h in headings:
            headings_by_page.setdefault(h.page, []).append(h)

        ordered_headings: list[DetectedHeading] = []
        heading_contents: list[list[dict[str, Any]]] = []
        preamble_items: list[dict[str, Any]] = []

        for page_num in selected_pages:
            page_w, _page_h = page_dims[page_num]
            lines = page_lines.get(page_num, [])
            rtl = is_rtl_dominant([ln.text for ln in lines])

            content_slots = _group_page_text_content(
                lines,
                page_num,
                body_size=body_size,
                excluded_line_indices=excluded_line_indices,
                page_links=page_links.get(page_num, []),
                content_cfg=cfg.content,
                dehyphenate=cfg.cleaning.dehyphenate,
            )

            # Add table and image slots using same column/reading-order mapping.
            extra_slots: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []
            for tbl in page_tables.get(page_num, []):
                extra_slots.append((tbl.bbox, table_to_content_dict(tbl)))
            for img_dict in page_images.get(page_num, []):
                ib = img_dict.get("bbox", [0.0, 0.0, 0.0, 0.0])
                extra_slots.append(
                    ((float(ib[0]), float(ib[1]), float(ib[2]), float(ib[3])), img_dict)
                )

            p_headings = headings_by_page.get(page_num, [])
            combined_bboxes = [b for b, _ in extra_slots] + [h.bbox for h in p_headings]
            # Include line bboxes when computing column gutters so extra/heading slots use page gutters!
            all_page_bboxes = [ln.bbox for ln in lines if not ln.noise_reason] + combined_bboxes
            all_keys = assign_column_reading_keys(all_page_bboxes, page_w, cfg.content, rtl=rtl)
            offset = len([ln for ln in lines if not ln.noise_reason])
            extra_keys = all_keys[offset : offset + len(extra_slots)]
            heading_keys = all_keys[offset + len(extra_slots) :]

            for skey, (_bbox, payload) in zip(extra_keys, extra_slots):
                content_slots.append(_ContentSlot(page=page_num, sort_key=skey, payload=payload))

            stream: list[tuple[tuple[int, int, float, float], int, Any]] = []
            for skey, h in zip(heading_keys, p_headings):
                # Order heading (priority 0) before content (priority 1) at identical coordinates.
                stream.append((skey, 0, h))
            for slot in content_slots:
                stream.append((slot.sort_key, 1, slot.payload))

            stream.sort(key=lambda item: (item[0], item[1]))

            for _skey, kind_prio, obj in stream:
                if kind_prio == 0:
                    ordered_headings.append(obj)
                    heading_contents.append([])
                else:
                    if heading_contents:
                        heading_contents[-1].append(obj)
                    else:
                        preamble_items.append(obj)

        doc_title = meta_title
        if not doc_title and ordered_headings:
            doc_title = ordered_headings[0].heading
        if not doc_title:
            doc_title = pdf_path.stem

        elapsed_ms = int(round((time.perf_counter() - t_start) * 1000))
        document = build_document_structure(
            title=doc_title,
            source_file=rel_source.as_posix(),
            sha256=sha256,
            metadata=metadata,
            headings=ordered_headings,
            heading_contents=heading_contents,
            preamble_items=preamble_items,
            warnings=warnings,
            cfg=cfg,
            processing_ms=elapsed_ms,
        )

        debug_payload = asdict(debug_report) if debug_report is not None else {}
        debug_payload["source_file"] = rel_source.as_posix()
        debug_payload["noise_removed_count"] = len(noise_map)
        return ExtractionResult(document=document, debug_info=debug_payload)
    finally:
        if plumber_doc is not None:
            try:
                plumber_doc.close()
            except Exception:
                pass
        doc.close()
