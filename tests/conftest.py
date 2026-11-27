"""Shared synthetic PDF builders for deterministic offline tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz


def make_png_bytes(width: int = 80, height: int = 60, rgb: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    """Create a valid PNG byte stream using PyMuPDF Pixmap (zero extra dependencies)."""
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height), False)
    pix.set_rect(pix.irect, rgb)
    return pix.tobytes("png")


def create_bookmarked_pdf(path: Path) -> Path:
    """Create a multi-page PDF with outline bookmarks, metadata, links, and body text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    doc.set_metadata(
        {
            "title": "System Architecture Guide",
            "author": "Engineering Team",
            "subject": "Deterministic PDF Parsing",
            "creationDate": "D:20261127120000Z",
        }
    )

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 60), "Executive Summary", fontsize=16, fontname="helv")
    p1.insert_text(
        (72, 95),
        "This preamble paragraph appears before the first bookmarked section.",
        fontsize=11,
        fontname="helv",
    )
    p1.insert_text((72, 140), "1. Overview", fontsize=18, fontname="hebo")
    p1.insert_text(
        (72, 170),
        "PDFtoJSON converts structured documents into validated JSON outlines. Visit example.org for specs.",
        fontsize=11,
        fontname="helv",
    )
    p1.insert_link(
        {
            "kind": fitz.LINK_URI,
            "from": fitz.Rect(380, 158, 460, 175),
            "uri": "https://example.org",
        }
    )
    p1.insert_text((72, 220), "1.1 Goals", fontsize=14, fontname="hebo")
    p1.insert_text(
        (72, 248),
        "Offline deterministic extraction without neural networks or external API calls.",
        fontsize=11,
        fontname="helv",
    )

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 80), "2. Deployment", fontsize=18, fontname="hebo")
    p2.insert_text(
        (72, 110),
        "Containers run CPU-only workloads in isolated environments.",
        fontsize=11,
        fontname="helv",
    )
    p2.insert_link(
        {
            "kind": fitz.LINK_GOTO,
            "from": fitz.Rect(72, 130, 190, 148),
            "page": 0,
            "to": fitz.Point(72, 140),
        }
    )
    p2.insert_text((72, 142), "Jump back to Overview", fontsize=11, fontname="helv")

    doc.set_toc(
        [
            [1, "1. Overview", 1, 140],
            [2, "1.1 Goals", 1, 220],
            [1, "2. Deployment", 2, 80],
        ]
    )
    doc.save(str(path))
    doc.close()
    return path


def create_heuristic_numbered_pdf(path: Path) -> Path:
    """Create a no-bookmarks PDF testing font clustering, numbering, level jumps, cleaning, and FPs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()

    for page_idx in range(3):
        page = doc.new_page(width=595, height=842)
        # Repeated header + footer + page number + disclaimer across all 3 pages.
        page.insert_text((72, 35), "ACME Technical Specification", fontsize=9, fontname="helv")
        page.insert_text(
            (72, 795),
            "Confidential - Internal Use Only. All rights reserved.",
            fontsize=8,
            fontname="helv",
        )
        page.insert_text((500, 815), f"Page {page_idx + 1} of 3", fontsize=9, fontname="helv")
        # Faint diagonal/light watermark.
        page.insert_text(
            (220, 420),
            "DRAFT",
            fontsize=32,
            fontname="hebo",
            color=(0.88, 0.88, 0.88),
        )

        if page_idx == 0:
            # Pre-heading text -> Preamble (embed TrueType text via htmlbox so Unicode ligatures survive).
            page.insert_htmlbox(
                fitz.Rect(72, 74, 520, 118),
                "<div style='font-family: sans-serif; font-size: 11pt; line-height: 1.3;'>"
                "Document Version 1.0 covers deterministic &#xfb01;le pro-<br/>"
                "cessing and &#xfb02;ow normalization."
                "</div>",
            )
            # Multi-line H1 heading.
            page.insert_text((72, 150), "1. Introduction to", fontsize=20, fontname="hebo")
            page.insert_text((72, 174), "Deterministic Extraction", fontsize=20, fontname="hebo")
            page.insert_text(
                (72, 210),
                "This section explains core pipeline stages in detail.",
                fontsize=11,
                fontname="helv",
            )
            # False positives: date, figure caption.
            page.insert_text((72, 240), "2026-11-27", fontsize=12, fontname="hebo")
            page.insert_text((72, 265), "Figure 1: Pipeline overview diagram", fontsize=11, fontname="hebo")
            # Subheading with level jump (1.1.1 -> H3 after H1, repaired to H2 when fix_level_jumps=True).
            page.insert_text((72, 315), "1.1.1 Deep Dive", fontsize=13, fontname="hebo")
            page.insert_text(
                (72, 345),
                "Detailed heuristics evaluate typography and layout spacing.",
                fontsize=11,
                fontname="helv",
            )
        elif page_idx == 1:
            # Duplicate heading name ("Deep Dive") to test unique slugs/ids.
            page.insert_text((72, 100), "2. Architecture", fontsize=20, fontname="hebo")
            page.insert_text(
                (72, 130),
                "The second section describes modular architecture.",
                fontsize=11,
                fontname="helv",
            )
            page.insert_text((72, 180), "Deep Dive", fontsize=15, fontname="hebo")
            page.insert_text(
                (72, 210),
                "Duplicate heading titles receive unique IDs and slugs.",
                fontsize=11,
                fontname="helv",
            )
        else:
            page.insert_text((72, 100), "Deep Dive", fontsize=15, fontname="hebo")
            page.insert_text(
                (72, 130),
                "Third page content continues cleanly.",
                fontsize=11,
                fontname="helv",
            )

    doc.save(str(path))
    doc.close()
    return path


def create_multicolumn_pdf(path: Path) -> Path:
    """Create a 2-column academic-style PDF with full-width header and 2-column sections."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # Full-width centered H1 title spanning across gutter.
    page.insert_text((150, 75), "Multi-Column Layout Analysis", fontsize=20, fontname="hebo")
    page.insert_text(
        (72, 105),
        "Full-width abstract spanning across the page width before two columns begin below.",
        fontsize=11,
        fontname="helv",
    )

    # Left column (x=55..275).
    page.insert_text((55, 160), "1. Left Column First", fontsize=14, fontname="hebo")
    y = 185
    for idx in range(10):
        page.insert_text(
            (55, y),
            f"Left column line {idx + 1} stays inside left.",
            fontsize=10.5,
            fontname="helv",
        )
        y += 16

    # Right column (x=320..540).
    page.insert_text((320, 160), "2. Right Column Second", fontsize=14, fontname="hebo")
    y = 185
    for idx in range(10):
        page.insert_text(
            (320, y),
            f"Right column line {idx + 1} reads after left.",
            fontsize=10.5,
            fontname="helv",
        )
        y += 16

    doc.save(str(path))
    doc.close()
    return path


def create_rich_content_pdf(path: Path) -> Path:
    """Create a PDF with nested lists, code, quote, footnote, image, caption, and links."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text((72, 70), "1. Rich Content Showcase", fontsize=18, fontname="hebo")
    page.insert_text((72, 100), "Standard paragraph introducing rich blocks.", fontsize=11, fontname="helv")

    # Unordered nested list.
    page.insert_text((72, 130), "• Top item alpha", fontsize=11, fontname="helv")
    page.insert_text((96, 148), "• Nested child one", fontsize=11, fontname="helv")
    page.insert_text((96, 166), "• Nested child two", fontsize=11, fontname="helv")
    page.insert_text((72, 184), "• Top item beta", fontsize=11, fontname="helv")

    # Indented blockquote.
    page.insert_text(
        (110, 220),
        "Determinism ensures identical inputs yield identical outputs.",
        fontsize=11,
        fontname="heit",
    )

    # Monospace code block.
    page.insert_text((72, 260), "def parse_pdf(path):", fontsize=10.5, fontname="cour")
    page.insert_text((88, 276), "return {'ok': True}", fontsize=10.5, fontname="cour")

    # Embedded image + caption.
    png_bytes = make_png_bytes(120, 80, (25, 90, 180))
    page.insert_image(fitz.Rect(72, 310, 192, 390), stream=png_bytes)
    page.insert_text((72, 408), "Figure 1: Embedded sample raster graphic", fontsize=10.5, fontname="helv")

    # Bottom footnote.
    page.insert_text(
        (72, 760),
        "1 This is an explanatory bottom-zone footnote.",
        fontsize=8.5,
        fontname="helv",
    )

    doc.save(str(path))
    doc.close()
    return path


def create_table_heavy_pdf(path: Path) -> Path:
    """Create a PDF with clean vector-bordered tables including header and merged cells."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text((72, 70), "1. Financial Metrics", fontsize=18, fontname="hebo")
    page.insert_text((72, 100), "Quarterly results appear in the table below.", fontsize=11, fontname="helv")

    # Draw a 4x3 grid table with merged header cell spanning cols 1-2 or clean 3x4 grid.
    x_cols = [72, 200, 340, 480]
    y_rows = [130, 160, 190, 220, 250]
    shape = page.new_shape()
    # Outer border + horizontal lines.
    for y in y_rows:
        shape.draw_line((x_cols[0], y), (x_cols[-1], y))
    # Vertical lines (omit middle vertical on row 0 to simulate merged header across cols 2-3? Keep standard grid).
    for x in x_cols:
        shape.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    headers = ["Metric", "Q1", "Q2"]
    data = [
        ["Revenue", "1200", "1450"],
        ["Margin", "42%", "45%"],
        ["Users", "10500", "12800"],
    ]
    for c_idx, h_text in enumerate(headers):
        page.insert_text((x_cols[c_idx] + 8, y_rows[0] + 20), h_text, fontsize=11, fontname="hebo")
    for r_idx, row in enumerate(data, start=1):
        for c_idx, cell_text in enumerate(row):
            page.insert_text(
                (x_cols[c_idx] + 8, y_rows[r_idx] + 20), cell_text, fontsize=10.5, fontname="helv"
            )

    doc.save(str(path))
    doc.close()
    return path


def create_scanned_pdf(path: Path) -> Path:
    """Create an image-only PDF with zero text layer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(50, 50, 545, 792), stream=make_png_bytes(200, 300, (200, 200, 200)))
    doc.save(str(path))
    doc.close()
    return path


def create_encrypted_pdf(path: Path, password: str = "secret123") -> Path:
    """Create an AES-encrypted PDF requiring user password to open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "1. Confidential Section", fontsize=18, fontname="hebo")
    page.insert_text((72, 115), "Protected content unlocked with valid password.", fontsize=11, fontname="helv")
    perm = fitz.PDF_PERM_PRINT | fitz.PDF_PERM_COPY
    doc.save(
        str(path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-" + password,
        user_pw=password,
        permissions=perm,
    )
    doc.close()
    return path


def create_rotated_mixed_pdf(path: Path) -> Path:
    """Create a mixed-orientation PDF (portrait page 1, rotated landscape page 2)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 80), "1. Portrait Page", fontsize=18, fontname="hebo")
    p1.insert_text((72, 110), "Normal vertical orientation.", fontsize=11, fontname="helv")

    p2 = doc.new_page(width=595, height=842)
    p2.set_rotation(90)
    p2.insert_text((72, 80), "2. Rotated Landscape Page", fontsize=18, fontname="hebo")
    p2.insert_text((72, 110), "Content on a 90-degree rotated page.", fontsize=11, fontname="helv")

    doc.save(str(path))
    doc.close()
    return path


def create_rtl_pdf(path: Path) -> Path:
    """Create a PDF with Arabic RTL text in 2 columns to test RTL handling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Use Noto or fallback Arial/helv? Wait: PyMuPDF base14 doesn't include Arabic glyphs;
    # inserting Unicode via html/insert_htmlbox works in PyMuPDF without external fonts!
    html = """
    <div dir="rtl" style="font-family: sans-serif; font-size: 12pt;">
      <h1>القسم الأول</h1>
      <p>مرحبا بكم في اختبار النصوص العربية في هذا المستند التجريبي.</p>
    </div>
    """
    page.insert_htmlbox(fitz.Rect(72, 72, 520, 400), html)
    doc.save(str(path))
    doc.close()
    return path


def create_corrupted_pdf(path: Path) -> Path:
    """Write invalid PDF bytes that fail parser opening."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.7\n%CORRUPTED_GARBAGE_BYTES_NOT_A_VALID_XREF\n")
    return path
