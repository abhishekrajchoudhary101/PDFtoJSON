"""Hyperlink extraction and spatial attachment to text blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import fitz


@dataclass(frozen=True)
class PageLink:
    """Normalized representation of a PDF hyperlink or internal destination."""

    kind: str  # "uri" or "internal"
    bbox: tuple[float, float, float, float]
    uri: str | None = None
    target_page: int | None = None  # 1-indexed


def extract_page_links(page: fitz.Page) -> list[PageLink]:
    """Extract URI and internal page links from a PyMuPDF page."""
    results: list[PageLink] = []
    try:
        raw_links = page.get_links() or []
    except Exception:
        return results

    for item in raw_links:
        rect = item.get("from")
        if rect is None:
            continue
        bbox = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        uri = item.get("uri")
        if uri and isinstance(uri, str) and uri.strip():
            results.append(PageLink(kind="uri", bbox=bbox, uri=uri.strip()))
            continue

        page_idx = item.get("page")
        if isinstance(page_idx, int) and page_idx >= 0:
            results.append(
                PageLink(kind="internal", bbox=bbox, target_page=page_idx + 1)
            )
    return results


def _rect_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _rect_area(r: tuple[float, float, float, float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def match_links_to_spans(
    spans: list[dict[str, Any]],
    page_links: list[PageLink],
    min_overlap_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Attach page links to the span text they cover inside a block or heading.

    Each span dict expects keys ``text`` and ``bbox``. Returns deduplicated
    link dictionaries compliant with ``link_ref`` in ``output_schema.json``.
    """
    if not spans or not page_links:
        return []

    attached: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str | int | None, str]] = set()

    for link in page_links:
        link_area = _rect_area(link.bbox)
        if link_area <= 0.0:
            continue
        covered_parts: list[str] = []
        for span in spans:
            sbbox = span.get("bbox")
            stext = str(span.get("text", "")).strip()
            if not sbbox or not stext:
                continue
            inter = _rect_intersection_area(
                (float(sbbox[0]), float(sbbox[1]), float(sbbox[2]), float(sbbox[3])),
                link.bbox,
            )
            span_area = _rect_area(
                (float(sbbox[0]), float(sbbox[1]), float(sbbox[2]), float(sbbox[3]))
            )
            if inter <= 0.0:
                continue
            denom = min(link_area, span_area) if span_area > 0 else link_area
            if denom > 0 and (inter / denom) >= min_overlap_ratio:
                covered_parts.append(stext)

        if not covered_parts:
            continue
        anchor_text = " ".join(covered_parts).strip()
        target_val: str | int | None = link.uri if link.kind == "uri" else link.target_page
        dedup_key = (link.kind, target_val, anchor_text)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        entry: dict[str, Any] = {
            "text": anchor_text,
            "kind": link.kind,
            "bbox": [round(v, 2) for v in link.bbox],
        }
        if link.kind == "uri" and link.uri is not None:
            entry["uri"] = link.uri
        elif link.kind == "internal" and link.target_page is not None:
            entry["target_page"] = link.target_page
        attached.append(entry)

    return attached
