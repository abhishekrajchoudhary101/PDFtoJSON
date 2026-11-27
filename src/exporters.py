"""Exporters for JSON, JSONL, Markdown, debug telemetry, and batch index manifests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def export_json(document: dict[str, Any], dest: Path) -> Path:
    """Write formatted UTF-8 JSON output with ensure_ascii=False."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(document, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return dest


def _iter_flat_sections(
    nodes: list[dict[str, Any]],
    ancestors: list[str] | None = None,
) -> list[tuple[list[str], dict[str, Any]]]:
    """Flatten nested outline nodes in pre-order traversal along with heading breadcrumbs."""
    trail = ancestors or []
    rows: list[tuple[list[str], dict[str, Any]]] = []
    for node in nodes:
        curr_trail = [*trail, str(node.get("heading", ""))]
        rows.append((curr_trail, node))
        children = node.get("children") or []
        if children:
            rows.extend(_iter_flat_sections(children, curr_trail))
    return rows


def export_jsonl(document: dict[str, Any], dest: Path) -> Path:
    """Write one JSON object per section in reading order."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    sections = _iter_flat_sections(document.get("outline", []))
    with dest.open("w", encoding="utf-8") as fh:
        if not sections:
            stub = {
                "schema_version": document.get("schema_version", "1.0"),
                "title": document.get("title", ""),
                "source_file": document.get("source_file", ""),
                "sha256": document.get("sha256", ""),
                "id": None,
                "level": None,
                "heading": "",
                "path": [],
                "content": [],
            }
            fh.write(json.dumps(stub, ensure_ascii=False) + "\n")
            return dest

        for trail, node in sections:
            record = {
                "schema_version": document.get("schema_version", "1.0"),
                "title": document.get("title", ""),
                "source_file": document.get("source_file", ""),
                "sha256": document.get("sha256", ""),
                "id": node["id"],
                "level": node["level"],
                "heading": node["heading"],
                "slug": node["slug"],
                "path": trail,
                "page_start": node["page_start"],
                "page_end": node["page_end"],
                "confidence": node["confidence"],
                "word_count": node["word_count"],
                "content": node["content"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return dest


def _render_list_items_md(
    items: list[Any],
    ordered: bool,
    depth: int = 0,
) -> list[str]:
    """Render nested list items as Markdown lines."""
    lines: list[str] = []
    indent = "  " * depth
    for idx, entry in enumerate(items, start=1):
        prefix = f"{idx}." if ordered else "-"
        if isinstance(entry, str):
            lines.append(f"{indent}{prefix} {entry}")
        elif isinstance(entry, dict):
            text = str(entry.get("text", "")).strip()
            lines.append(f"{indent}{prefix} {text}")
            children = entry.get("children") or []
            if children:
                lines.extend(_render_list_items_md(children, ordered=ordered, depth=depth + 1))
    return lines


def _escape_md_cell(val: str) -> str:
    return val.replace("|", "\\|").replace("\n", " ").strip()


def _render_table_md(header: list[str], rows: list[list[str]]) -> list[str]:
    """Render a GFM Markdown table from header and rows."""
    col_count = max(
        len(header),
        max((len(r) for r in rows), default=0),
    )
    if col_count == 0:
        return []
    eff_header = list(header) + [""] * (col_count - len(header))
    if not header and rows:
        eff_header = [f"Col {i + 1}" for i in range(col_count)]
    lines = [
        "| " + " | ".join(_escape_md_cell(c) for c in eff_header) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for row in rows:
        padded = list(row) + [""] * (col_count - len(row))
        lines.append("| " + " | ".join(_escape_md_cell(c) for c in padded) + " |")
    return lines


def _render_content_item_md(item: dict[str, Any]) -> list[str]:
    """Render a single typed content item into Markdown lines."""
    itype = item.get("type", "")
    if itype == "paragraph":
        return [str(item.get("text", "")).strip()]
    if itype == "list":
        return _render_list_items_md(
            item.get("items", []),
            ordered=bool(item.get("ordered", False)),
        )
    if itype == "table":
        return _render_table_md(item.get("header", []), item.get("rows", []))
    if itype == "image":
        path = str(item.get("path", ""))
        page = item.get("page", 1)
        return [f"![Image (page {page})](../{path})"]
    if itype == "code":
        code_text = str(item.get("text", ""))
        return ["```", code_text, "```"]
    if itype == "quote":
        lines = str(item.get("text", "")).splitlines() or [""]
        return [f"> {line}" for line in lines]
    if itype == "figure_caption":
        return [f"*{str(item.get('text', '')).strip()}*"]
    if itype == "footnote":
        marker = item.get("marker")
        text = str(item.get("text", "")).strip()
        return [f"[^{marker}]: {text}" if marker else f"> Note: {text}"]
    if itype == "link":
        text = str(item.get("text", "")).strip()
        if item.get("kind") == "uri" and item.get("uri"):
            return [f"[{text}]({item['uri']})"]
        if item.get("kind") == "internal" and item.get("target_page"):
            return [f"[{text}](#page-{item['target_page']})"]
        return [text]
    return []


def _render_section_md(node: dict[str, Any], out_lines: list[str]) -> None:
    lvl_str = str(node.get("level", "H1"))
    lvl_num = int(lvl_str[1:]) if lvl_str.startswith("H") and lvl_str[1:].isdigit() else 1
    hashes = "#" * max(1, min(6, lvl_num))
    out_lines.append(f"{hashes} {node.get('heading', '').strip()}")
    out_lines.append("")

    for item in node.get("content", []):
        rendered = _render_content_item_md(item)
        if rendered:
            out_lines.extend(rendered)
            out_lines.append("")

    for child in node.get("children", []):
        _render_section_md(child, out_lines)


def export_markdown(document: dict[str, Any], dest: Path) -> Path:
    """Export extracted document structure to readable GitHub-flavored Markdown."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    meta = document.get("metadata", {})
    lines.append("<!--")
    lines.append(f"title: {document.get('title', '')}")
    lines.append(f"source_file: {document.get('source_file', '')}")
    lines.append(f"page_count: {meta.get('page_count', 0)}")
    lines.append(f"sha256: {document.get('sha256', '')}")
    lines.append("-->")
    lines.append("")

    for node in document.get("outline", []):
        _render_section_md(node, lines)

    content = "\n".join(lines).rstrip() + "\n"
    dest.write_text(content, encoding="utf-8")
    return dest


def export_debug(debug_info: dict[str, Any], dest: Path) -> Path:
    """Write font-size histogram and heading candidate scoring telemetry."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(debug_info, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return dest


def export_index(
    entries: list[dict[str, Any]],
    dest: Path,
    *,
    total_ms: int,
) -> Path:
    """Write output/index.json manifest sorted deterministically by source_file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    sorted_entries = sorted(entries, key=lambda item: str(item.get("source_file", "")))
    ok_count = sum(1 for e in sorted_entries if e.get("status") == "ok")
    failed_count = sum(1 for e in sorted_entries if e.get("status") == "failed")
    skipped_count = sum(1 for e in sorted_entries if e.get("status") == "skipped")

    manifest = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total": len(sorted_entries),
            "ok": ok_count,
            "failed": failed_count,
            "skipped": skipped_count,
            "total_ms": max(0, int(total_ms)),
        },
        "files": sorted_entries,
    }
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return dest
