"""Deterministic text normalization, de-hyphenation, and noise detection."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from src.config import CleaningConfig

LIGATURE_MAP: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "\u0132": "IJ",
    "\u0133": "ij",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}

_LIGATURE_TRANS = str.maketrans(LIGATURE_MAP)
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_DIGIT_MASK_RE = re.compile(r"\d+")
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:[-–—|]\s*)?"
    r"(?:(?:page|pg\.?|p\.?)\s*)?"
    r"(?:\d{1,5}(?:\s*(?:of|/)\s*\d{1,5})?|[ivxlcdm]{1,6})"
    r"(?:\s*[-–—|])?\s*$",
    re.IGNORECASE,
)
_EXPLICIT_PAGE_X_OF_Y_RE = re.compile(
    r"^\s*(?:page|pg\.?|p\.?)\s*\d{1,5}(?:\s*(?:of|/)\s*\d{1,5})?\s*$",
    re.IGNORECASE,
)
_WATERMARK_KEYWORDS = (
    "confidential",
    "draft",
    "do not distribute",
    "internal use only",
    "watermark",
    "sample only",
    "uncontrolled copy",
)
_DISCLAIMER_KEYWORDS = (
    "confidential",
    "proprietary",
    "all rights reserved",
    "do not distribute",
    "without prior written",
    "internal use only",
    "copyright",
    "disclaimer",
    "strictly private",
)
_KEEP_HYPHEN_PREFIXES = {
    "e",
    "co",
    "re",
    "pre",
    "post",
    "non",
    "sub",
    "anti",
    "self",
    "well",
    "multi",
    "cross",
    "high",
    "low",
    "full",
    "part",
    "open",
    "real",
    "end",
    "up",
}


def clean_text(
    text: str,
    *,
    normalize_unicode: bool = True,
    fix_ligatures: bool = True,
    collapse_spaces: bool = True,
) -> str:
    """Normalize ligatures, Unicode composition, and spacing in extracted text."""
    if not text:
        return ""
    if fix_ligatures:
        text = text.translate(_LIGATURE_TRANS)
    if normalize_unicode:
        text = unicodedata.normalize("NFKC", text)
    # Remove ASCII control characters except tab and newline.
    text = "".join(
        ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch) != "Cc"
    )
    if collapse_spaces:
        text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def dehyphenate_lines(lines: list[str], *, enabled: bool = True) -> str:
    """Join wrapped lines while repairing line-break hyphenation deterministically."""
    if not lines:
        return ""
    cleaned_lines = [line.strip() for line in lines if line and line.strip()]
    if not cleaned_lines:
        return ""
    if not enabled:
        return " ".join(cleaned_lines)

    out_parts: list[str] = [cleaned_lines[0]]
    for nxt in cleaned_lines[1:]:
        prev = out_parts[-1]
        if prev.endswith("\u00ad"):
            out_parts[-1] = prev[:-1] + nxt
            continue
        if len(prev) >= 3 and prev[-1] in ("-", "\u2010"):
            # Extract trailing alphabetic token before hyphen.
            match_prev = re.search(r"([A-Za-z]{2,})[-‐]$", prev)
            match_next = re.match(r"^([a-z][A-Za-z]*)", nxt)
            if match_prev and match_next:
                prefix = match_prev.group(1).lower()
                if prefix not in _KEEP_HYPHEN_PREFIXES:
                    out_parts[-1] = prev[:-1] + nxt
                    continue
        out_parts.append(nxt)
    return _MULTI_SPACE_RE.sub(" ", " ".join(out_parts)).strip()


def is_page_number_text(text: str, in_edge_zone: bool = False) -> bool:
    """Return True if text represents a standalone page number or 'Page X of Y'."""
    stripped = clean_text(text)
    if not stripped or len(stripped) > 36:
        return False
    if _EXPLICIT_PAGE_X_OF_Y_RE.match(stripped):
        return True
    if in_edge_zone and _PAGE_NUM_RE.match(stripped):
        return True
    return False


def is_disclaimer_text(text: str) -> bool:
    """Return True if text matches common repeated legal/confidentiality disclaimers."""
    lowered = clean_text(text).lower()
    if not lowered or len(lowered) > 280:
        return False
    return any(keyword in lowered for keyword in _DISCLAIMER_KEYWORDS)


def _normalize_template(text: str) -> str:
    """Normalize text for cross-page repetition matching by masking digits."""
    cleaned = clean_text(text).lower()
    return _DIGIT_MASK_RE.sub("#", cleaned)


@dataclass(frozen=True)
class PageLineStub:
    """Lightweight line representation used for cross-page noise analysis."""

    page_num: int
    line_index: int
    text: str
    bbox: tuple[float, float, float, float]
    page_width: float
    page_height: float
    is_diagonal: bool = False
    is_light_color: bool = False


class NoiseDetector:
    """Identifies repeated headers, footers, page numbers, watermarks, and disclaimers."""

    def __init__(self, config: CleaningConfig) -> None:
        self.config = config

    def detect_noise(
        self,
        stubs: list[PageLineStub],
        total_pages: int,
    ) -> dict[tuple[int, int], str]:
        """Return mapping of (page_num, line_index) -> noise reason string."""
        noise_map: dict[tuple[int, int], str] = {}
        if total_pages <= 0 or not stubs:
            return noise_map

        # Group edge-zone lines and centered/watermark lines across pages.
        header_buckets: dict[tuple[str, int], list[PageLineStub]] = defaultdict(list)
        footer_buckets: dict[tuple[str, int], list[PageLineStub]] = defaultdict(list)
        watermark_buckets: dict[str, list[PageLineStub]] = defaultdict(list)
        disclaimer_buckets: dict[str, list[PageLineStub]] = defaultdict(list)

        for stub in stubs:
            text = clean_text(stub.text)
            if not text:
                noise_map[(stub.page_num, stub.line_index)] = "empty"
                continue

            height = max(stub.page_height, 1.0)
            y_mid_norm = ((stub.bbox[1] + stub.bbox[3]) * 0.5) / height
            in_header = y_mid_norm <= self.config.header_zone_ratio
            in_footer = y_mid_norm >= (1.0 - self.config.footer_zone_ratio)

            if self.config.strip_page_numbers and is_page_number_text(
                text, in_edge_zone=(in_header or in_footer)
            ):
                noise_map[(stub.page_num, stub.line_index)] = "page_number"
                continue

            # Immediate single-page diagonal or faint watermark check.
            lowered = text.lower()
            if self.config.strip_watermarks and (
                stub.is_diagonal
                or (
                    stub.is_light_color
                    and any(kw in lowered for kw in _WATERMARK_KEYWORDS)
                )
            ):
                noise_map[(stub.page_num, stub.line_index)] = "watermark"
                continue

            # Quantize y-zone to ~4% page height bins to require same y-zone.
            y_bin = int(round(y_mid_norm / 0.04))
            template = _normalize_template(text)

            if in_header and len(text) <= 160:
                header_buckets[(template, y_bin)].append(stub)
            elif in_footer and len(text) <= 160:
                footer_buckets[(template, y_bin)].append(stub)

            if self.config.strip_watermarks and len(text) <= 80:
                watermark_buckets[text.lower()].append(stub)

            if self.config.strip_disclaimers and is_disclaimer_text(text):
                disclaimer_buckets[template].append(stub)

        if total_pages >= 2:
            self._mark_repeated_bucket(
                header_buckets,
                total_pages,
                self.config.repeated_header_footer_min_ratio,
                "repeated_header",
                noise_map,
            )
            self._mark_repeated_bucket(
                footer_buckets,
                total_pages,
                self.config.repeated_header_footer_min_ratio,
                "repeated_footer",
                noise_map,
            )
            self._mark_repeated_text_bucket(
                disclaimer_buckets,
                total_pages,
                self.config.disclaimer_min_ratio,
                "repeated_disclaimer",
                noise_map,
            )
            self._mark_watermark_bucket(watermark_buckets, total_pages, noise_map)

        return noise_map

    def _mark_repeated_bucket(
        self,
        buckets: dict[tuple[str, int], list[PageLineStub]],
        total_pages: int,
        min_ratio: float,
        reason: str,
        noise_map: dict[tuple[int, int], str],
    ) -> None:
        for _key, items in buckets.items():
            unique_pages = {item.page_num for item in items}
            if len(unique_pages) >= 2 and (len(unique_pages) / total_pages) > min_ratio:
                for item in items:
                    noise_map.setdefault((item.page_num, item.line_index), reason)

    def _mark_repeated_text_bucket(
        self,
        buckets: dict[str, list[PageLineStub]],
        total_pages: int,
        min_ratio: float,
        reason: str,
        noise_map: dict[tuple[int, int], str],
    ) -> None:
        for _key, items in buckets.items():
            unique_pages = {item.page_num for item in items}
            if len(unique_pages) >= 2 and (len(unique_pages) / total_pages) >= min_ratio:
                for item in items:
                    noise_map.setdefault((item.page_num, item.line_index), reason)

    def _mark_watermark_bucket(
        self,
        buckets: dict[str, list[PageLineStub]],
        total_pages: int,
        noise_map: dict[tuple[int, int], str],
    ) -> None:
        for text_key, items in buckets.items():
            unique_pages = {item.page_num for item in items}
            if len(unique_pages) < 2:
                continue
            ratio = len(unique_pages) / total_pages
            if ratio <= self.config.watermark_min_ratio:
                continue
            is_kw = any(kw in text_key for kw in _WATERMARK_KEYWORDS)
            # Check if repeated at consistent center-ish location or matching watermark keywords.
            y_positions = Counter(
                round(((item.bbox[1] + item.bbox[3]) * 0.5) / max(item.page_height, 1.0), 1)
                for item in items
            )
            top_y, top_count = y_positions.most_common(1)[0]
            centered_mid = 0.2 <= top_y <= 0.8 and top_count >= len(unique_pages) * 0.7
            if is_kw and (centered_mid or any(item.is_light_color for item in items)):
                for item in items:
                    noise_map.setdefault((item.page_num, item.line_index), "watermark")
