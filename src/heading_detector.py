"""Bookmark-first and heuristic heading extraction with confidence scoring."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import fitz

from src.cleaner import clean_text, is_page_number_text
from src.config import ContentConfig, HeadingConfig

_BOLD_FONT_TOKENS = ("bold", "black", "heavy", "demi", "semibold", "extrabold", "medi")
_ITALIC_FONT_TOKENS = ("italic", "oblique", "slant")

_CAPTION_RE = re.compile(
    r"^(?:figure|fig\.?|table|chart|diagram|graph|image|listing|exhibit)\s+"
    r"(?:\d+(?:[.:]\d+)*|[ivxlcdm]+)\s*(?:[:.\-–—]|$|\s+[A-Za-z])",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"^(?:"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{2,4})?|"
    r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:,?\s+\d{2,4})?"
    r")$",
    re.IGNORECASE,
)
_URL_OR_EMAIL_RE = re.compile(
    r"^(?:https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+)$",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^[•·∙‣◦▪▫●○■□▸▹►\-–—*]\s+")

# Heading numbering patterns ordered from most specific to general.
_CHAPTER_PART_RE = re.compile(
    r"^(?:chapter|part)\s+(?:\d+|[ivxlcdm]+)\b(?:[:.\-\s]+.+)?$",
    re.IGNORECASE,
)
_SECTION_APPENDIX_RE = re.compile(
    r"^(?:section|appendix)\s+(?:(\d+(?:\.\d+)*)|([A-Z](?:\.\d+)*))\b(?:[:.\-\s]+.+)?$",
    re.IGNORECASE,
)
_DECIMAL_NUMBERING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")
_ROMAN_NUMBERING_RE = re.compile(r"^([IVXLCDM]{1,6})\.\s+(\S.*)$")
_ALPHA_NUMBERING_RE = re.compile(r"^([A-Z]|\([a-z0-9]+\))\.\s+(\S.*)$|^\(([a-z0-9]{1,3})\)\s+(\S.*)$")

_PUNCT_OR_SPACE_RE = re.compile(r"[^\w]+", re.UNICODE)


def _normalize_font_family(font_name: str) -> str:
    """Strip PDF subset prefixes (e.g. 'ABCDEF+Arial-BoldMT') to base family."""
    if "+" in font_name:
        font_name = font_name.split("+", 1)[1]
    base = re.split(r"[-,]", font_name, maxsplit=1)[0]
    return base.strip().lower()


def is_monospace_font(font_name: str, flags: int, keywords: list[str]) -> bool:
    """Return True if PDF span flags or font name indicates monospace font."""
    if flags & 8:
        return True
    lowered = font_name.lower()
    return any(kw.lower() in lowered for kw in keywords)


@dataclass
class SpanRecord:
    """Single styled text span extracted from PyMuPDF get_text('dict')."""

    text: str
    size: float
    font: str
    font_family: str
    bold: bool
    italic: bool
    mono: bool
    color: int
    bbox: tuple[float, float, float, float]
    is_diagonal: bool = False


@dataclass
class LineRecord:
    """Single visual line assembled from one or more spans on a page."""

    page_num: int
    line_index: int
    text: str
    bbox: tuple[float, float, float, float]
    page_width: float
    page_height: float
    dominant_size: float
    dominant_font: str
    dominant_family: str
    dominant_color: int
    bold: bool
    italic: bool
    mono: bool
    spans: list[SpanRecord] = field(default_factory=list)
    gap_above: float = 0.0
    noise_reason: str | None = None
    in_table: bool = False


@dataclass
class DetectedHeading:
    """Final accepted heading with hierarchy level, bbox, and confidence score."""

    level: int
    heading: str
    page: int
    bbox: tuple[float, float, float, float]
    confidence: float
    source: str  # "bookmarks" or "heuristic"
    line_indices: list[tuple[int, int]] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CandidateDebugRecord:
    """Detailed debug trace for each evaluated heading candidate."""

    page: int
    text: str
    bbox: list[float]
    font_size: float
    bold: bool
    italic: bool
    status: str  # "accepted" or "rejected"
    confidence: float
    assigned_level: int | None
    reason: str
    signals: dict[str, float] = field(default_factory=dict)


@dataclass
class HeadingDebugReport:
    """Debug output written when --debug is active."""

    mode: str
    body_size: float
    body_font_family: str
    body_color: int
    font_size_histogram: dict[str, int]
    size_clusters: list[dict[str, Any]]
    accepted_count: int
    rejected_count: int
    candidates: list[dict[str, Any]]


def _rect_overlaps(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    min_ratio: float = 0.25,
) -> bool:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return False
    inter = (x1 - x0) * (y1 - y0)
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return (inter / area_a) >= min_ratio


def extract_page_lines(
    page: fitz.Page,
    page_num: int,
    content_cfg: ContentConfig,
    table_bboxes: list[tuple[float, float, float, float]] | None = None,
) -> list[LineRecord]:
    """Extract ordered LineRecord items from a PyMuPDF page."""
    rect = page.rect
    page_w = float(rect.width)
    page_h = float(rect.height)
    table_bboxes = table_bboxes or []

    text_dict = page.get_text("dict")
    lines_out: list[LineRecord] = []
    line_idx = 0

    for blk in text_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for raw_line in blk.get("lines", []):
            line_dir = raw_line.get("dir", (1.0, 0.0))
            is_diag = abs(float(line_dir[0])) < 0.9 and abs(float(line_dir[1])) < 0.9
            spans_out: list[SpanRecord] = []
            raw_parts: list[str] = []

            for raw_span in raw_line.get("spans", []):
                stext = clean_text(str(raw_span.get("text", "")), collapse_spaces=False)
                if not stext.strip():
                    if stext:
                        raw_parts.append(" ")
                    continue
                font_name = str(raw_span.get("font", ""))
                flags = int(raw_span.get("flags", 0))
                size = float(raw_span.get("size", 0.0))
                color = int(raw_span.get("color", 0))
                sbbox_raw = raw_span.get("bbox", raw_line.get("bbox", (0, 0, 0, 0)))
                sbbox = (
                    float(sbbox_raw[0]),
                    float(sbbox_raw[1]),
                    float(sbbox_raw[2]),
                    float(sbbox_raw[3]),
                )
                font_lower = font_name.lower()
                is_bold = bool(flags & 16) or any(tok in font_lower for tok in _BOLD_FONT_TOKENS)
                is_italic = bool(flags & 2) or any(
                    tok in font_lower for tok in _ITALIC_FONT_TOKENS
                )
                is_mono = is_monospace_font(font_name, flags, content_cfg.code_font_keywords)

                spans_out.append(
                    SpanRecord(
                        text=stext,
                        size=size,
                        font=font_name,
                        font_family=_normalize_font_family(font_name),
                        bold=is_bold,
                        italic=is_italic,
                        mono=is_mono,
                        color=color,
                        bbox=sbbox,
                        is_diagonal=is_diag,
                    )
                )
                raw_parts.append(stext)

            if not spans_out:
                continue

            joined = clean_text("".join(raw_parts))
            if not joined:
                continue

            lb = raw_line.get("bbox", spans_out[0].bbox)
            line_bbox = (float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]))

            # Character-weighted dominant style properties for the line.
            size_weights: Counter[float] = Counter()
            font_weights: Counter[str] = Counter()
            family_weights: Counter[str] = Counter()
            color_weights: Counter[int] = Counter()
            bold_chars = 0
            italic_chars = 0
            mono_chars = 0
            total_chars = 0

            for sp in spans_out:
                w = max(len(sp.text.strip()), 1)
                total_chars += w
                size_weights[round(sp.size, 1)] += w
                font_weights[sp.font] += w
                family_weights[sp.font_family] += w
                color_weights[sp.color] += w
                if sp.bold:
                    bold_chars += w
                if sp.italic:
                    italic_chars += w
                if sp.mono:
                    mono_chars += w

            in_tbl = any(_rect_overlaps(line_bbox, tb, min_ratio=0.35) for tb in table_bboxes)
            line_idx += 1
            lines_out.append(
                LineRecord(
                    page_num=page_num,
                    line_index=line_idx,
                    text=joined,
                    bbox=line_bbox,
                    page_width=page_w,
                    page_height=page_h,
                    dominant_size=size_weights.most_common(1)[0][0],
                    dominant_font=font_weights.most_common(1)[0][0],
                    dominant_family=family_weights.most_common(1)[0][0],
                    dominant_color=color_weights.most_common(1)[0][0],
                    bold=(bold_chars / max(total_chars, 1)) >= 0.55,
                    italic=(italic_chars / max(total_chars, 1)) >= 0.55,
                    mono=(mono_chars / max(total_chars, 1)) >= 0.65,
                    spans=spans_out,
                    in_table=in_tbl,
                )
            )

    # Sort lines in multi-column / RTL-aware reading order, then compute gap_above.
    lines_out = sort_lines_reading_order(lines_out, content_cfg)
    return lines_out


def is_rtl_dominant(texts: list[str]) -> bool:
    """Return True if majority of directional alphabetic characters are RTL."""
    rtl_count = 0
    ltr_count = 0
    for txt in texts:
        for ch in txt:
            bidi = unicodedata.bidirectional(ch)
            if bidi in ("R", "AL"):
                rtl_count += 1
            elif bidi == "L":
                ltr_count += 1
    return rtl_count > ltr_count and rtl_count >= 10


def detect_column_gutters(
    bboxes: list[tuple[float, float, float, float]],
    page_width: float,
    min_gap_pt: float = 18.0,
) -> list[tuple[float, float]]:
    """Detect vertical whitespace gutters separating multi-column text regions."""
    if page_width <= 0 or len(bboxes) < 6:
        return []

    narrow = [b for b in bboxes if (b[2] - b[0]) < page_width * 0.54]
    if len(narrow) < 6:
        return []

    width_int = max(int(round(page_width)), 1)
    occupancy = [0] * width_int
    for x0, _y0, x1, _y1 in narrow:
        start = max(0, int(x0))
        end = min(width_int, int(x1))
        for x in range(start, end):
            occupancy[x] += 1

    # Search interior region [20%, 80%] of page width for near-zero occupancy gutters.
    search_start = int(width_int * 0.20)
    search_end = int(width_int * 0.80)
    max_tolerable = max(0, int(len(narrow) * 0.05))

    gutters: list[tuple[float, float]] = []
    run_start: int | None = None
    for x in range(search_start, search_end):
        if occupancy[x] <= max_tolerable:
            if run_start is None:
                run_start = x
        else:
            if run_start is not None and (x - run_start) >= min_gap_pt:
                gutters.append((float(run_start), float(x)))
            run_start = None
    if run_start is not None and (search_end - run_start) >= min_gap_pt:
        gutters.append((float(run_start), float(search_end)))

    # Keep gutters that genuinely have substantive narrow lines on BOTH sides.
    valid_gutters: list[tuple[float, float]] = []
    for g0, g1 in gutters:
        mid = (g0 + g1) * 0.5
        left_cnt = sum(1 for b in narrow if b[2] <= g0 + 4.0)
        right_cnt = sum(1 for b in narrow if b[0] >= g1 - 4.0)
        crossing = sum(1 for b in narrow if b[0] < mid - 4.0 and b[2] > mid + 4.0)
        if left_cnt >= 3 and right_cnt >= 3 and crossing <= max_tolerable:
            valid_gutters.append((g0, g1))
    return valid_gutters


def assign_column_reading_keys(
    items: list[tuple[float, float, float, float]],
    page_width: float,
    content_cfg: ContentConfig,
    rtl: bool = False,
) -> list[tuple[int, int, float, float]]:
    """Compute reading-order sort keys (band_idx, col_order, y0, x0) for page bboxes."""
    if not items:
        return []
    if not content_cfg.detect_columns:
        return [(0, 0, round(b[1], 1), -b[0] if rtl else b[0]) for b in items]

    gutters = detect_column_gutters(
        items, page_width, min_gap_pt=content_cfg.column_gap_min_pt
    )
    if not gutters:
        return [(0, 0, round(b[1], 1), -b[0] if rtl else b[0]) for b in items]

    gutter_mids = [(g0 + g1) * 0.5 for g0, g1 in gutters]
    num_cols = len(gutter_mids) + 1

    def _classify(bbox: tuple[float, float, float, float]) -> int | None:
        """Return column index 0..C-1 or None if item spans across a gutter."""
        x0, _y0, x1, _y1 = bbox
        tol = page_width * content_cfg.column_gutter_tolerance
        crossed = [m for m in gutter_mids if x0 < (m - tol) and x1 > (m + tol)]
        if crossed:
            return None
        center = (x0 + x1) * 0.5
        col = 0
        for mid in gutter_mids:
            if center > mid:
                col += 1
        return col

    col_assignments = [_classify(b) for b in items]
    # Spanning items define vertical band boundaries so content above/below a full-width
    # banner stays strictly before/after that banner.
    spanning_ys = sorted(
        items[i][1] for i, col in enumerate(col_assignments) if col is None
    )

    keys: list[tuple[int, int, float, float]] = []
    for bbox, col in zip(items, col_assignments):
        y0, x0 = bbox[1], bbox[0]
        if col is None:
            # Find band where spanning item sits directly after items with y0 < bbox.y0.
            band = sum(1 for sy in spanning_ys if sy < y0) * 2 + 1
            col_ord = 0
        else:
            band = sum(1 for sy in spanning_ys if sy <= y0) * 2
            col_ord = (num_cols - 1 - col) if rtl else col
        keys.append((band, col_ord, round(y0, 1), -x0 if rtl else x0))
    return keys


def sort_lines_reading_order(
    lines: list[LineRecord],
    content_cfg: ContentConfig,
) -> list[LineRecord]:
    """Sort lines in reading order (column- and RTL-aware) and compute gap_above."""
    if not lines:
        return lines
    page_w = lines[0].page_width
    rtl = is_rtl_dominant([ln.text for ln in lines])
    bboxes = [ln.bbox for ln in lines]
    keys = assign_column_reading_keys(bboxes, page_w, content_cfg, rtl=rtl)
    paired = sorted(zip(keys, lines), key=lambda pair: pair[0])

    sorted_lines: list[LineRecord] = []
    prev_col_key: tuple[int, int] | None = None
    prev_y1: float | None = None
    for key, ln in paired:
        col_key = (key[0], key[1])
        if prev_col_key != col_key or prev_y1 is None:
            ln.gap_above = ln.dominant_size * 2.0
            prev_y1 = ln.bbox[3]
        else:
            ln.gap_above = max(0.0, ln.bbox[1] - prev_y1)
            prev_y1 = max(prev_y1, ln.bbox[3])
        prev_col_key = col_key
        sorted_lines.append(ln)
    return sorted_lines


def _norm_match_text(text: str) -> str:
    return _PUNCT_OR_SPACE_RE.sub("", clean_text(text).lower())


def detect_headings_from_bookmarks(
    doc: fitz.Document,
    page_lines: dict[int, list[LineRecord]],
    allowed_pages: set[int] | None,
    max_depth: int,
) -> tuple[list[DetectedHeading], HeadingDebugReport] | None:
    """Extract headings from PDF outline/bookmarks when present."""
    try:
        toc = doc.get_toc(simple=False) or []
    except Exception:
        toc = []
    if not toc:
        return None

    headings: list[DetectedHeading] = []
    candidates_debug: list[dict[str, Any]] = []
    used_lines: set[tuple[int, int]] = set()

    for entry in toc:
        if len(entry) < 3:
            continue
        raw_lvl = int(entry[0])
        title = clean_text(str(entry[1]))
        page_num = int(entry[2])
        if not title or page_num < 1:
            continue
        if allowed_pages is not None and page_num not in allowed_pages:
            continue

        level = max(1, min(raw_lvl, max_depth))
        dest = entry[3] if len(entry) > 3 and isinstance(entry[3], dict) else {}
        dest_point = dest.get("to")
        target_x = float(dest_point.x) if dest_point is not None and hasattr(dest_point, "x") else 0.0
        target_y = float(dest_point.y) if dest_point is not None and hasattr(dest_point, "y") else 0.0

        matched_lines: list[tuple[int, int]] = []
        bbox = (max(0.0, target_x), max(0.0, target_y), max(0.0, target_x), max(0.0, target_y))
        norm_title = _norm_match_text(title)
        lines = page_lines.get(page_num, [])

        best_line: LineRecord | None = None
        best_dist = float("inf")
        for ln in lines:
            if (ln.page_num, ln.line_index) in used_lines or ln.noise_reason:
                continue
            norm_line = _norm_match_text(ln.text)
            if not norm_line:
                continue
            if norm_line == norm_title or (
                len(norm_title) >= 4
                and (norm_title in norm_line or norm_line in norm_title)
                and abs(len(norm_title) - len(norm_line)) <= max(8, len(norm_title) // 2)
            ):
                dist = abs(ln.bbox[1] - target_y) if target_y > 0 else ln.bbox[1]
                if dist < best_dist:
                    best_dist = dist
                    best_line = ln

        if best_line is not None:
            bbox = best_line.bbox
            matched_lines.append((best_line.page_num, best_line.line_index))
            used_lines.add((best_line.page_num, best_line.line_index))

        headings.append(
            DetectedHeading(
                level=level,
                heading=title,
                page=page_num,
                bbox=bbox,
                confidence=1.0,
                source="bookmarks",
                line_indices=matched_lines,
            )
        )
        candidates_debug.append(
            asdict(
                CandidateDebugRecord(
                    page=page_num,
                    text=title,
                    bbox=[round(v, 2) for v in bbox],
                    font_size=best_line.dominant_size if best_line else 0.0,
                    bold=best_line.bold if best_line else False,
                    italic=best_line.italic if best_line else False,
                    status="accepted",
                    confidence=1.0,
                    assigned_level=level,
                    reason="bookmark_toc",
                    signals={"bookmark": 1.0},
                )
            )
        )

    if not headings:
        return None

    headings.sort(key=lambda h: (h.page, h.bbox[1], h.bbox[0]))
    debug_report = HeadingDebugReport(
        mode="bookmarks",
        body_size=0.0,
        body_font_family="",
        body_color=0,
        font_size_histogram={},
        size_clusters=[],
        accepted_count=len(headings),
        rejected_count=0,
        candidates=candidates_debug,
    )
    return headings, debug_report


def _detect_numbering_depth(text: str) -> tuple[bool, int | None]:
    """Return (has_numbering, explicit_depth) for structured heading prefixes."""
    if _CHAPTER_PART_RE.match(text):
        return True, 1
    sec_match = _SECTION_APPENDIX_RE.match(text)
    if sec_match:
        num_part = sec_match.group(1) or sec_match.group(2)
        depth = num_part.count(".") + 1
        return True, depth
    dec_match = _DECIMAL_NUMBERING_RE.match(text)
    if dec_match:
        num_str, rest = dec_match.group(1), dec_match.group(2).strip()
        # Avoid false positives like "2026. The year..." or "100. Percent..."
        first_seg = int(num_str.split(".", 1)[0])
        if first_seg > 99 and "." not in num_str:
            return False, None
        # Single-number without dot requires uppercase/letter start on heading title.
        if "." not in num_str and rest and not rest[0].isupper() and not rest[0].isdigit():
            return False, None
        depth = num_str.count(".") + 1
        return True, depth
    roman_match = _ROMAN_NUMBERING_RE.match(text)
    if roman_match:
        return True, 1
    alpha_match = _ALPHA_NUMBERING_RE.match(text)
    if alpha_match:
        if alpha_match.group(3):
            return True, 3
        return True, 2
    return False, None


def _cluster_larger_sizes(
    histogram: dict[float, int],
    body_size: float,
    tolerance: float,
    max_depth: int,
) -> list[dict[str, Any]]:
    """Cluster distinct font sizes significantly larger than body_size."""
    larger_sizes = sorted(
        (sz for sz, cnt in histogram.items() if sz >= body_size + tolerance and cnt > 0),
        reverse=True,
    )
    if not larger_sizes:
        return []

    clusters: list[list[float]] = []
    for sz in larger_sizes:
        if not clusters or (clusters[-1][-1] - sz) > tolerance:
            clusters.append([sz])
        else:
            clusters[-1].append(sz)

    cluster_Summaries: list[dict[str, Any]] = []
    for idx, grp in enumerate(clusters[:max_depth], start=1):
        cluster_Summaries.append(
            {
                "rank": idx,
                "min_size": round(min(grp), 2),
                "max_size": round(max(grp), 2),
                "sizes": [round(v, 2) for v in grp],
                "char_count": sum(histogram[v] for v in grp),
            }
        )
    return cluster_Summaries


def _can_merge_lines(
    prev: LineRecord,
    nxt: LineRecord,
    cfg: HeadingConfig,
) -> bool:
    """Return True if consecutive lines belong to the same multi-line heading."""
    if prev.page_num != nxt.page_num:
        return False
    if prev.noise_reason or nxt.noise_reason or prev.in_table or nxt.in_table:
        return False
    if prev.mono or nxt.mono:
        return False
    if abs(prev.dominant_size - nxt.dominant_size) > cfg.size_cluster_tolerance:
        return False
    if prev.bold != nxt.bold or prev.dominant_family != nxt.dominant_family:
        return False
    if prev.dominant_color != nxt.dominant_color:
        return False

    line_h = max(prev.bbox[3] - prev.bbox[1], prev.dominant_size)
    v_gap = nxt.bbox[1] - prev.bbox[3]
    if v_gap < -line_h * 0.4 or v_gap > line_h * cfg.merge_line_gap_ratio:
        return False

    # Check horizontal alignment (left-aligned or both centered).
    prev_mid = (prev.bbox[0] + prev.bbox[2]) * 0.5
    nxt_mid = (nxt.bbox[0] + nxt.bbox[2]) * 0.5
    page_mid = prev.page_width * 0.5
    both_centered = (
        abs(prev_mid - page_mid) <= prev.page_width * cfg.center_tolerance_ratio
        and abs(nxt_mid - page_mid) <= nxt.page_width * cfg.center_tolerance_ratio
    )
    same_left = abs(prev.bbox[0] - nxt.bbox[0]) <= 25.0
    if not (same_left or both_centered):
        return False

    # Do not merge if prev looks like a finished sentence or caption or list bullet.
    prev_txt = prev.text.strip()
    if prev_txt.endswith(".") and not _detect_numbering_depth(prev_txt)[0]:
        return False
    if _CAPTION_RE.match(prev_txt) or _BULLET_PREFIX_RE.match(prev_txt):
        return False
    if _BULLET_PREFIX_RE.match(nxt.text.strip()) or _detect_numbering_depth(nxt.text.strip())[0]:
        return False

    combined_text = f"{prev_txt} {nxt.text.strip()}"
    if len(combined_text) > cfg.max_heading_chars or len(combined_text.split()) > cfg.max_heading_words:
        return False
    return True


@dataclass
class _CandidateGroup:
    lines: list[LineRecord]
    text: str
    bbox: tuple[float, float, float, float]
    dominant_size: float
    dominant_family: str
    dominant_color: int
    bold: bool
    italic: bool
    mono: bool
    gap_above: float


def _merge_candidate_groups(
    lines: list[LineRecord],
    cfg: HeadingConfig,
) -> list[_CandidateGroup]:
    """Group consecutive same-style heading-eligible lines per page."""
    groups: list[_CandidateGroup] = []
    i = 0
    while i < len(lines):
        curr = lines[i]
        group_lines = [curr]
        if cfg.merge_consecutive_lines:
            j = i + 1
            while j < len(lines) and _can_merge_lines(group_lines[-1], lines[j], cfg):
                group_lines.append(lines[j])
                j += 1
            i = j
        else:
            i += 1

        # Wait: only keep merged multi-line block if it actually has non-body/heading cues,
        # otherwise splitting ordinary body lines doesn't matter because body lines will be rejected.
        # Still, keeping multi-line blocks separate only when styled differently from plain body avoids
        # fusing an ordinary paragraph's first lines if it happened to be small.
        merged_text = " ".join(ln.text.strip() for ln in group_lines).strip()
        x0 = min(ln.bbox[0] for ln in group_lines)
        y0 = min(ln.bbox[1] for ln in group_lines)
        x1 = max(ln.bbox[2] for ln in group_lines)
        y1 = max(ln.bbox[3] for ln in group_lines)
        groups.append(
            _CandidateGroup(
                lines=group_lines,
                text=merged_text,
                bbox=(x0, y0, x1, y1),
                dominant_size=group_lines[0].dominant_size,
                dominant_family=group_lines[0].dominant_family,
                dominant_color=group_lines[0].dominant_color,
                bold=group_lines[0].bold,
                italic=group_lines[0].italic,
                mono=group_lines[0].mono,
                gap_above=group_lines[0].gap_above,
            )
        )
    return groups


def _pre_reject_reason(group: _CandidateGroup, body_size: float, cfg: HeadingConfig) -> str | None:
    """Return explicit rejection reason for false-positive candidates, or None."""
    txt = group.text.strip()
    if not txt or not any(ch.isalnum() for ch in txt):
        return "empty_or_punctuation"
    if any(ln.noise_reason for ln in group.lines):
        reasons = [ln.noise_reason for ln in group.lines if ln.noise_reason]
        return f"noise:{reasons[0]}"
    if any(ln.in_table for ln in group.lines):
        return "inside_table"
    if _CAPTION_RE.match(txt):
        return "figure_or_table_caption"
    if _DATE_RE.match(txt):
        return "date_string"
    if is_page_number_text(txt, in_edge_zone=False):
        return "page_number"
    if _URL_OR_EMAIL_RE.match(txt):
        return "url_or_email"
    if _BULLET_PREFIX_RE.match(txt):
        return "list_bullet"
    if group.mono and group.dominant_size < body_size * 1.25:
        return "monospace_code"
    if len(txt) > cfg.max_heading_chars or len(txt.split()) > cfg.max_heading_words:
        return "too_long"
    return None


def detect_headings_heuristic(
    page_lines: dict[int, list[LineRecord]],
    cfg: HeadingConfig,
    max_depth: int,
) -> tuple[list[DetectedHeading], HeadingDebugReport]:
    """Detect headings using font clustering, numbering, layout, and scoring heuristics."""
    all_lines = [
        ln
        for page_num in sorted(page_lines)
        for ln in page_lines[page_num]
        if not ln.noise_reason and not ln.in_table
    ]

    size_hist: Counter[float] = Counter()
    family_hist: Counter[str] = Counter()
    color_hist: Counter[int] = Counter()
    gaps: list[float] = []

    for ln in all_lines:
        char_count = max(len(ln.text), 1)
        size_hist[round(ln.dominant_size, 1)] += char_count
        family_hist[ln.dominant_family] += char_count
        color_hist[ln.dominant_color] += char_count
        if 0.0 < ln.gap_above < ln.dominant_size * 4.0:
            gaps.append(ln.gap_above)

    if not size_hist:
        return [], HeadingDebugReport(
            mode="heuristic",
            body_size=0.0,
            body_font_family="",
            body_color=0,
            font_size_histogram={},
            size_clusters=[],
            accepted_count=0,
            rejected_count=0,
            candidates=[],
        )

    body_size = size_hist.most_common(1)[0][0]
    body_family = family_hist.most_common(1)[0][0]
    body_color = color_hist.most_common(1)[0][0]
    median_gap = statistics.median(gaps) if gaps else body_size * 0.4

    clusters = _cluster_larger_sizes(
        dict(size_hist), body_size, cfg.size_cluster_tolerance, max_depth
    )

    def _size_cluster_rank(sz: float) -> int | None:
        for cl in clusters:
            if (cl["min_size"] - cfg.size_cluster_tolerance * 0.5) <= sz <= (
                cl["max_size"] + cfg.size_cluster_tolerance * 0.5
            ):
                return int(cl["rank"])
        return None

    detected: list[DetectedHeading] = []
    candidates_debug: list[dict[str, Any]] = []
    weights = cfg.weights
    penalties = cfg.penalties

    # Calibrated denominator so large or bold+structured headings score ~0.65-0.98
    # while plain body lines or unbolded single-number list items stay below threshold.
    norm_denom = max(
        weights.font_size + weights.bold + weights.short_length + weights.no_trailing_period + weights.vertical_gap,
        0.80,
    )

    for page_num in sorted(page_lines):
        groups = _merge_candidate_groups(page_lines[page_num], cfg)
        for g_idx, grp in enumerate(groups):
            rejection = _pre_reject_reason(grp, body_size, cfg)
            if rejection is not None:
                # Log interesting rejections (skip logging every normal long body paragraph to keep debug readable,
                # unless it's larger/bold or rejected for specific non-length reason).
                if rejection != "too_long" or grp.bold or grp.dominant_size >= body_size + cfg.size_cluster_tolerance:
                    candidates_debug.append(
                        asdict(
                            CandidateDebugRecord(
                                page=page_num,
                                text=grp.text[:160],
                                bbox=[round(v, 2) for v in grp.bbox],
                                font_size=round(grp.dominant_size, 2),
                                bold=grp.bold,
                                italic=grp.italic,
                                status="rejected",
                                confidence=0.0,
                                assigned_level=None,
                                reason=rejection,
                            )
                        )
                    )
                continue

            txt = grp.text.strip()
            words = txt.split()
            word_count = len(words)
            alpha_chars = [ch for ch in txt if ch.isalpha()]

            # Skip candidates smaller than body size (e.g. footnotes, small labels)
            # unless strongly numbered + bold.
            if grp.dominant_size < body_size - cfg.size_cluster_tolerance:
                candidates_debug.append(
                    asdict(
                        CandidateDebugRecord(
                            page=page_num,
                            text=txt,
                            bbox=[round(v, 2) for v in grp.bbox],
                            font_size=round(grp.dominant_size, 2),
                            bold=grp.bold,
                            italic=grp.italic,
                            status="rejected",
                            confidence=0.0,
                            assigned_level=None,
                            reason="smaller_than_body",
                        )
                    )
                )
                continue

            # Compute individual heuristic signals in [0, 1].
            size_delta = grp.dominant_size - body_size
            if size_delta >= cfg.size_cluster_tolerance:
                ratio = min(1.0, 0.65 + (size_delta / max(body_size * 0.7, 1.0)))
                sig_size = ratio
            else:
                sig_size = 0.0

            sig_bold = 1.0 if grp.bold else 0.0
            has_num, num_depth = _detect_numbering_depth(txt)
            # Differentiate bare "1. Item" at body size + non-bold from multi-level/explicit numbering.
            is_bare_single_decimal = bool(re.match(r"^\d+\.\s+", txt))
            if has_num:
                if is_bare_single_decimal and sig_size == 0.0 and not grp.bold:
                    # Check if adjacent candidate group is also a bare numbered line (ordered list).
                    adj_list = False
                    for offset in (-1, 1):
                        n_idx = g_idx + offset
                        if 0 <= n_idx < len(groups):
                            nb = groups[n_idx]
                            if (
                                re.match(r"^\d+\.\s+", nb.text.strip())
                                and not nb.bold
                                and abs(nb.bbox[0] - grp.bbox[0]) <= 15.0
                            ):
                                adj_list = True
                    sig_num = 0.15 if adj_list else 0.55
                else:
                    sig_num = 1.0
            else:
                sig_num = 0.0

            sig_caps = (
                1.0
                if len(alpha_chars) >= cfg.min_all_caps_alpha_chars
                and all(ch.isupper() for ch in alpha_chars)
                else 0.0
            )
            if word_count <= 8:
                sig_short = 1.0
            elif word_count <= 14:
                sig_short = 0.6
            else:
                sig_short = 0.2

            ends_period = txt.endswith(".") or txt.endswith(";") or txt.endswith(",")
            sig_no_period = 0.0 if ends_period else 1.0

            sig_gap = (
                1.0
                if grp.gap_above >= max(median_gap * cfg.vertical_gap_multiplier, body_size * 0.65)
                else 0.0
            )
            page_w = grp.lines[0].page_width
            line_w = grp.bbox[2] - grp.bbox[0]
            line_mid = (grp.bbox[0] + grp.bbox[2]) * 0.5
            sig_centered = (
                1.0
                if line_w < page_w * 0.78
                and abs(line_mid - page_w * 0.5) <= page_w * cfg.center_tolerance_ratio
                else 0.0
            )
            sig_font_chg = 1.0 if grp.dominant_family != body_family else 0.0
            sig_color_chg = 1.0 if grp.dominant_color != body_color else 0.0

            raw_score = (
                weights.font_size * sig_size
                + weights.bold * sig_bold
                + weights.numbering * sig_num
                + weights.all_caps * sig_caps
                + weights.short_length * sig_short
                + weights.no_trailing_period * sig_no_period
                + weights.vertical_gap * sig_gap
                + weights.centered * sig_centered
                + weights.font_change * sig_font_chg
                + weights.color_change * sig_color_chg
            )

            # Apply penalties.
            if ends_period and not has_num:
                raw_score -= penalties.trailing_period
            if grp.italic and not grp.bold and sig_size == 0.0 and not has_num:
                raw_score -= penalties.italic_only_body_size
            # Penalize sentence fragments that start lowercase without numbering/caps/size.
            if alpha_chars and alpha_chars[0].islower() and not has_num and sig_size == 0.0:
                raw_score -= 0.20

            confidence = round(max(0.0, min(1.0, raw_score / norm_denom)), 4)

            signals_map = {
                "font_size": round(sig_size, 3),
                "bold": sig_bold,
                "numbering": sig_num,
                "all_caps": sig_caps,
                "short_length": round(sig_short, 3),
                "no_trailing_period": sig_no_period,
                "vertical_gap": sig_gap,
                "centered": sig_centered,
                "font_change": sig_font_chg,
                "color_change": sig_color_chg,
            }

            # Require at least one typographic or structural heading cue (prevents short plain lines from passing).
            has_structural_cue = any(
                (sig_size > 0, sig_bold > 0, sig_num > 0, sig_caps > 0, sig_centered > 0)
            )
            if not has_structural_cue or confidence < cfg.confidence_threshold:
                # Only record non-trivial near-misses or styled lines in debug log.
                if has_structural_cue or confidence >= 0.25:
                    candidates_debug.append(
                        asdict(
                            CandidateDebugRecord(
                                page=page_num,
                                text=txt,
                                bbox=[round(v, 2) for v in grp.bbox],
                                font_size=round(grp.dominant_size, 2),
                                bold=grp.bold,
                                italic=grp.italic,
                                status="rejected",
                                confidence=confidence,
                                assigned_level=None,
                                reason="below_threshold" if has_structural_cue else "no_structural_cue",
                                signals=signals_map,
                            )
                        )
                    )
                continue

            # Assign heading level 1..max_depth.
            if cfg.numbering_overrides_size and has_num and num_depth is not None:
                level = max(1, min(num_depth, max_depth))
            else:
                cluster_rank = _size_cluster_rank(grp.dominant_size)
                if cluster_rank is not None:
                    level = max(1, min(cluster_rank, max_depth))
                else:
                    # Body-sized bold/CAPS/centered heading: rank below size clusters.
                    fallback_lvl = len(clusters) + 1
                    if sig_caps > 0 and grp.bold:
                        fallback_lvl = max(1, len(clusters))
                    level = max(1, min(fallback_lvl, max_depth))

            detected.append(
                DetectedHeading(
                    level=level,
                    heading=txt,
                    page=page_num,
                    bbox=grp.bbox,
                    confidence=confidence,
                    source="heuristic",
                    line_indices=[(ln.page_num, ln.line_index) for ln in grp.lines],
                )
            )
            candidates_debug.append(
                asdict(
                    CandidateDebugRecord(
                        page=page_num,
                        text=txt,
                        bbox=[round(v, 2) for v in grp.bbox],
                        font_size=round(grp.dominant_size, 2),
                        bold=grp.bold,
                        italic=grp.italic,
                        status="accepted",
                        confidence=confidence,
                        assigned_level=level,
                        reason="accepted",
                        signals=signals_map,
                    )
                )
            )

    accepted_count = len(detected)
    rejected_count = sum(1 for c in candidates_debug if c["status"] == "rejected")
    debug_report = HeadingDebugReport(
        mode="heuristic",
        body_size=round(body_size, 2),
        body_font_family=body_family,
        body_color=body_color,
        font_size_histogram={str(k): v for k, v in sorted(size_hist.items())},
        size_clusters=clusters,
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        candidates=candidates_debug,
    )
    return detected, debug_report
