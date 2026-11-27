"""Embedded image extraction and PNG export via PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz

from src.config import ContentConfig


@dataclass
class ExtractedImage:
    """Extracted embedded image with saved path and page coordinates."""

    page: int
    bbox: tuple[float, float, float, float]
    path: str
    width: int
    height: int


def _fallback_image_bboxes(page: fitz.Page) -> list[tuple[float, float, float, float]]:
    """Collect image-block bboxes from page dict when get_image_rects returns empty."""
    bboxes: list[tuple[float, float, float, float]] = []
    try:
        text_dict = page.get_text("dict")
    except Exception:
        return bboxes
    for blk in text_dict.get("blocks", []):
        if blk.get("type") == 1 and "bbox" in blk:
            b = blk["bbox"]
            bboxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    return bboxes


def _save_pixmap_as_png(doc: fitz.Document, xref: int, smask: int, dest: Path) -> tuple[int, int] | None:
    """Decode a PDF image xref safely into RGB/RGBA PNG on disk."""
    pix: fitz.Pixmap | None = None
    alpha_pix: fitz.Pixmap | None = None
    rgb_pix: fitz.Pixmap | None = None
    try:
        pix = fitz.Pixmap(doc, xref)
        if smask and smask > 0:
            try:
                mask = fitz.Pixmap(doc, smask)
                if pix.width == mask.width and pix.height == mask.height:
                    if pix.colorspace is not None and pix.colorspace.n > 3:
                        base_rgb = fitz.Pixmap(fitz.csRGB, pix)
                        alpha_pix = fitz.Pixmap(base_rgb, mask)
                        base_rgb = None
                    else:
                        alpha_pix = fitz.Pixmap(pix, mask)
                    pix = alpha_pix
            except Exception:
                pass

        if pix.colorspace is not None and pix.colorspace.n not in (1, 3):
            rgb_pix = fitz.Pixmap(fitz.csRGB, pix)
            pix = rgb_pix
        elif pix.n - pix.alpha not in (1, 3):
            rgb_pix = fitz.Pixmap(fitz.csRGB, pix)
            pix = rgb_pix

        dest.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(dest))
        return int(pix.width), int(pix.height)
    except Exception:
        return None
    finally:
        # Help GC release C-level pixmap buffers promptly on large PDFs.
        del pix, alpha_pix, rgb_pix


def extract_page_images(
    doc: fitz.Document,
    page: fitz.Page,
    page_num: int,
    *,
    output_dir: Path,
    rel_doc_stem: Path,
    config: ContentConfig,
    extract_files: bool = True,
    warnings: list[str] | None = None,
) -> list[ExtractedImage]:
    """Extract embedded images on a page, optionally writing PNGs to output/images."""
    extracted: list[ExtractedImage] = []
    try:
        raw_images = page.get_images(full=True) or []
    except Exception as exc:
        if warnings is not None:
            warnings.append(f"Page {page_num}: failed listing images ({exc}).")
        return extracted

    if not raw_images:
        return extracted

    fallback_bboxes = _fallback_image_bboxes(page)
    fallback_idx = 0
    seen_placements: set[tuple[int, int, int, int, int]] = set()
    img_counter = 0

    for img_info in raw_images:
        xref = int(img_info[0])
        smask = int(img_info[1]) if len(img_info) > 1 else 0
        raw_w = int(img_info[2]) if len(img_info) > 2 else 0
        raw_h = int(img_info[3]) if len(img_info) > 3 else 0

        if raw_w and raw_w < config.image_min_width:
            continue
        if raw_h and raw_h < config.image_min_height:
            continue

        try:
            rects = page.get_image_rects(xref) or []
        except Exception:
            rects = []

        if not rects:
            if fallback_idx < len(fallback_bboxes):
                rects = [fitz.Rect(*fallback_bboxes[fallback_idx])]
                fallback_idx += 1
            else:
                rects = [fitz.Rect(0.0, 0.0, float(raw_w), float(raw_h))]

        for rect in rects:
            bbox = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            dedup_key = (
                xref,
                int(round(bbox[0])),
                int(round(bbox[1])),
                int(round(bbox[2])),
                int(round(bbox[3])),
            )
            if dedup_key in seen_placements:
                continue
            seen_placements.add(dedup_key)

            img_counter += 1
            rel_img_path = Path("images") / rel_doc_stem / f"page{page_num}_img{img_counter}.png"
            saved_w, saved_h = raw_w, raw_h

            if extract_files:
                abs_dest = output_dir / rel_img_path
                dims = _save_pixmap_as_png(doc, xref, smask, abs_dest)
                if dims is None:
                    if warnings is not None:
                        warnings.append(
                            f"Page {page_num}: skipped unreadable image xref={xref}."
                        )
                    continue
                saved_w, saved_h = dims

            if saved_w < config.image_min_width or saved_h < config.image_min_height:
                if extract_files:
                    abs_dest = output_dir / rel_img_path
                    if abs_dest.exists():
                        abs_dest.unlink(missing_ok=True)
                continue

            extracted.append(
                ExtractedImage(
                    page=page_num,
                    bbox=bbox,
                    path=rel_img_path.as_posix(),
                    width=saved_w,
                    height=saved_h,
                )
            )

    return extracted


def image_to_content_dict(img: ExtractedImage) -> dict[str, Any]:
    """Convert ExtractedImage into schema-compliant content item."""
    return {
        "type": "image",
        "path": img.path,
        "page": img.page,
        "bbox": [round(v, 2) for v in img.bbox],
        "width": img.width,
        "height": img.height,
    }
