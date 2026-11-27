"""Deterministic 200-page PDF throughput benchmark (pages/sec)."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import fitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.extractor import extract_pdf  # noqa: E402
from src.validator import assert_valid_document  # noqa: E402


def generate_200_page_pdf(dest: Path, page_count: int = 200) -> Path:
    """Create a realistic 200-page PDF with chapters, subheadings, prose, tables, and footers."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for p in range(1, page_count + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 36), "PDFtoJSON Benchmark Document", fontsize=9, fontname="helv")
        page.insert_text((480, 810), f"Page {p} of {page_count}", fontsize=9, fontname="helv")

        y = 85
        if p % 10 == 1:
            chap = (p // 10) + 1
            page.insert_text((72, y), f"Chapter {chap}: System Module {chap}", fontsize=20, fontname="hebo")
            y += 34
        if p % 2 == 1:
            page.insert_text((72, y), f"{(p // 10) + 1}.{p} Section Analysis", fontsize=14, fontname="hebo")
            y += 26

        for para in range(4):
            page.insert_text(
                (72, y),
                f"Paragraph {para + 1} on page {p} evaluates deterministic rule-based extraction throughput.",
                fontsize=11,
                fontname="helv",
            )
            y += 18
            page.insert_text(
                (72, y),
                "Additional sentence line with normal typography, spacing, and punctuation.",
                fontsize=11,
                fontname="helv",
            )
            y += 28

        if p % 20 == 0:
            x_cols = [72, 220, 370, 500]
            y_rows = [y, y + 24, y + 48, y + 72]
            shape = page.new_shape()
            for ry in y_rows:
                shape.draw_line((x_cols[0], ry), (x_cols[-1], ry))
            for rx in x_cols:
                shape.draw_line((rx, y_rows[0]), (rx, y_rows[-1]))
            shape.finish(color=(0, 0, 0), width=0.8)
            shape.commit()
            for ci, txt in enumerate(["Metric", "Mean", "P95"]):
                page.insert_text((x_cols[ci] + 6, y_rows[0] + 16), txt, fontsize=10, fontname="hebo")
            for ri, row in enumerate([["Latency", "4.2", "7.1"], ["Memory", "38", "44"]], start=1):
                for ci, txt in enumerate(row):
                    page.insert_text((x_cols[ci] + 6, y_rows[ri] + 16), txt, fontsize=10, fontname="helv")

    doc.save(str(dest))
    doc.close()
    return dest


def run_benchmark(page_count: int = 200) -> None:
    """Generate a 200-page PDF, run extraction, validate schema, and report pages/sec."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        pdf_path = generate_200_page_pdf(tmp_dir / "bench_200p.pdf", page_count=page_count)
        cfg = load_config(PROJECT_ROOT / "config.yaml")
        cfg.processing.extract_images = False

        t0 = time.perf_counter()
        res = extract_pdf(
            pdf_path,
            rel_source=Path("bench_200p.pdf"),
            output_dir=tmp_dir / "output",
            cfg=cfg,
        )
        elapsed = time.perf_counter() - t0
        assert_valid_document(res.document)

        pages_per_sec = page_count / max(elapsed, 1e-6)
        stats = res.document["stats"]
        print(f"Benchmark pages:   {page_count}")
        print(f"Elapsed seconds:   {elapsed:.3f}s")
        print(f"Throughput:        {pages_per_sec:.2f} pages/sec")
        print(
            f"Extracted stats:   headings={stats['headings']}, words={stats['words']}, "
            f"tables={stats['tables']}"
        )


if __name__ == "__main__":
    run_benchmark(200)
