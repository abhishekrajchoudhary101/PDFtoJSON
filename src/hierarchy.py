"""Hierarchy assembly, level-jump repair, preamble handling, and stats calculation."""

from __future__ import annotations

from typing import Any

from src.config import AppConfig
from src.heading_detector import DetectedHeading
from src.schema import SCHEMA_VERSION, UniqueSlugRegistry


def _count_item_words(item: dict[str, Any]) -> int:
    """Count words contributed by a single extracted content item."""
    itype = item.get("type", "")
    if itype in ("paragraph", "quote", "figure_caption", "footnote", "link", "code"):
        return len(str(item.get("text", "")).split())
    if itype == "list":
        total = 0

        def _walk_items(entries: list[Any]) -> None:
            nonlocal total
            for entry in entries:
                if isinstance(entry, str):
                    total += len(entry.split())
                elif isinstance(entry, dict):
                    total += len(str(entry.get("text", "")).split())
                    if "children" in entry and isinstance(entry["children"], list):
                        _walk_items(entry["children"])

        _walk_items(item.get("items", []))
        return total
    if itype == "table":
        total = sum(len(str(cell).split()) for cell in item.get("header", []))
        for row in item.get("rows", []):
            total += sum(len(str(cell).split()) for cell in row)
        return total
    return 0


def _collect_item_counts(item: dict[str, Any]) -> tuple[int, int, int]:
    """Return (words, tables, images) for a single content item."""
    itype = item.get("type", "")
    words = _count_item_words(item)
    tables = 1 if itype == "table" else 0
    images = 1 if itype == "image" else 0
    return words, tables, images


def _normalize_levels(
    headings: list[DetectedHeading],
    fix_level_jumps: bool,
    max_depth: int,
) -> list[int]:
    """Resolve final heading depths (1..max_depth), optionally repairing jumps."""
    if not headings:
        return []
    if not fix_level_jumps:
        return [max(1, min(h.level, max_depth)) for h in headings]

    # Stack of (original_level, assigned_level) preserves nested relationships
    # while ensuring levels never jump by more than +1 from their active parent.
    stack: list[tuple[int, int]] = []
    resolved: list[int] = []
    for h in headings:
        orig = max(1, min(h.level, 6))
        while stack and stack[-1][0] >= orig:
            stack.pop()
        if not stack:
            assigned = 1
        else:
            assigned = min(max_depth, stack[-1][1] + 1)
        stack.append((orig, assigned))
        resolved.append(assigned)
    return resolved


def _make_section_node(
    *,
    sec_id: str,
    level: int,
    heading: str,
    slug: str,
    page_start: int,
    bbox: tuple[float, float, float, float],
    confidence: float,
    content: list[dict[str, Any]],
    links: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an initial section node dictionary conforming to output_schema.json."""
    max_content_page = max(
        (int(item.get("page", page_start)) for item in content),
        default=page_start,
    )
    word_count = sum(_count_item_words(item) for item in content)
    node: dict[str, Any] = {
        "id": sec_id,
        "level": f"H{level}",
        "heading": heading,
        "slug": slug,
        "page_start": page_start,
        "page_end": max(page_start, max_content_page),
        "bbox": [round(float(v), 2) for v in bbox],
        "confidence": round(float(confidence), 4),
        "word_count": word_count,
        "content": content,
        "children": [],
    }
    if links:
        node["links"] = links
    return node


def _propagate_page_ends(nodes: list[dict[str, Any]]) -> int:
    """Recursively update page_end across children and return max page_end."""
    max_end = 1
    for node in nodes:
        end_p = max(int(node["page_start"]), int(node["page_end"]))
        if node["children"]:
            child_end = _propagate_page_ends(node["children"])
            end_p = max(end_p, child_end)
        node["page_end"] = end_p
        max_end = max(max_end, end_p)
    return max_end


def build_document_structure(
    *,
    title: str,
    source_file: str,
    sha256: str,
    metadata: dict[str, Any],
    headings: list[DetectedHeading],
    heading_contents: list[list[dict[str, Any]]],
    preamble_items: list[dict[str, Any]],
    warnings: list[str],
    cfg: AppConfig,
    processing_ms: int,
) -> dict[str, Any]:
    """Assemble final schema-compliant document with toc, outline tree/flat list, and stats."""
    registry = UniqueSlugRegistry()
    no_content = cfg.processing.no_content
    flat_mode = cfg.processing.flat
    max_depth = cfg.processing.max_depth

    outline: list[dict[str, Any]] = []
    toc: list[dict[str, Any]] = []
    total_words = 0
    total_tables = 0
    total_images = 0

    def _tally(items: list[dict[str, Any]]) -> None:
        nonlocal total_words, total_tables, total_images
        for it in items:
            w, t, im = _collect_item_counts(it)
            total_words += w
            total_tables += t
            total_images += im

    # Pre-heading content goes into a synthetic Preamble node.
    if preamble_items and cfg.hierarchy.create_preamble and not no_content:
        p_id = registry.next_id()
        p_slug = registry.next_slug(cfg.hierarchy.preamble_title)
        first_page = min(int(it.get("page", 1)) for it in preamble_items)
        _tally(preamble_items)
        preamble_node = _make_section_node(
            sec_id=p_id,
            level=1,
            heading=cfg.hierarchy.preamble_title,
            slug=p_slug,
            page_start=max(1, first_page),
            bbox=(0.0, 0.0, 0.0, 0.0),
            confidence=1.0,
            content=preamble_items,
        )
        outline.append(preamble_node)
        toc.append(
            {
                "id": p_id,
                "level": "H1",
                "heading": cfg.hierarchy.preamble_title,
                "page": max(1, first_page),
            }
        )

    levels = _normalize_levels(headings, cfg.hierarchy.fix_level_jumps, max_depth)
    node_stack: list[tuple[int, dict[str, Any]]] = []

    for heading_obj, lvl, raw_items in zip(headings, levels, heading_contents):
        items = [] if no_content else raw_items
        _tally(items)

        sec_id = registry.next_id()
        slug = registry.next_slug(heading_obj.heading)
        node = _make_section_node(
            sec_id=sec_id,
            level=lvl,
            heading=heading_obj.heading,
            slug=slug,
            page_start=max(1, heading_obj.page),
            bbox=heading_obj.bbox,
            confidence=heading_obj.confidence,
            content=items,
            links=heading_obj.links or None,
        )
        toc.append(
            {
                "id": sec_id,
                "level": f"H{lvl}",
                "heading": heading_obj.heading,
                "page": max(1, heading_obj.page),
            }
        )

        if flat_mode:
            outline.append(node)
        else:
            # Pop ancestors with level >= current so skipped levels still nest safely.
            while node_stack and node_stack[-1][0] >= lvl:
                node_stack.pop()
            if node_stack:
                node_stack[-1][1]["children"].append(node)
            else:
                outline.append(node)
            node_stack.append((lvl, node))

    if outline:
        _propagate_page_ends(outline)

    return {
        "schema_version": SCHEMA_VERSION,
        "title": title,
        "source_file": source_file,
        "sha256": sha256,
        "metadata": metadata,
        "stats": {
            "headings": len(toc),
            "words": total_words,
            "tables": total_tables,
            "images": total_images,
            "processing_ms": max(0, int(processing_ms)),
        },
        "toc": toc,
        "outline": outline,
        "warnings": warnings,
    }
