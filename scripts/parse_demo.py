"""Demonstrate basic text and heading extraction from policy PDFs."""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf as fitz


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
REPORT_PATH = ROOT_DIR / "docs" / "evidence" / "day1" / "parse_report.md"
SCANNED_CHAR_LIMIT = 50


def clean_text(raw: str) -> str:
    """Clean document text split into pages with form-feed separators."""
    pages = raw.split("\f")
    if not pages:
        return ""

    page_lines = [[line.strip() for line in page.splitlines()] for page in pages]
    first_lines = [next((line for line in lines if line), "") for lines in page_lines]
    last_lines = [
        next((line for line in reversed(lines) if line), "") for lines in page_lines
    ]
    page_count = len(pages)
    repeated_headers = {
        line
        for line, count in Counter(first_lines).items()
        if page_count > 1 and line and count / page_count > 0.8
    }
    repeated_footers = {
        line
        for line, count in Counter(last_lines).items()
        if page_count > 1 and line and count / page_count > 0.8
    }

    cleaned_pages: list[str] = []
    for lines, header, footer in zip(page_lines, first_lines, last_lines):
        nonempty_indices = [index for index, line in enumerate(lines) if line]
        if header in repeated_headers and nonempty_indices:
            lines[nonempty_indices[0]] = ""
        if footer in repeated_footers and nonempty_indices:
            lines[nonempty_indices[-1]] = ""
        page_text = "\n".join(lines)
        page_text = re.sub(r"(?<=\w)-\n(?=\w)", "", page_text)
        page_text = re.sub(r"\n{3,}", "\n\n", page_text)
        cleaned_pages.append("\n".join(line.strip() for line in page_text.splitlines()).strip())
    return "\f".join(cleaned_pages)


def extract_headings(page: fitz.Page) -> list[str]:
    spans: list[tuple[str, float]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span["text"].strip()
                if text:
                    spans.append((text, float(span["size"])))

    if not spans:
        return []

    sizes = sorted(size for _, size in spans)
    threshold = sizes[max(0, math.ceil(len(sizes) * 0.9) - 1)]
    headings: list[str] = []
    for text, size in spans:
        is_all_caps = any(character.isalpha() for character in text) and text.isupper()
        if (size >= threshold or (is_all_caps and len(text) < 80)) and text not in headings:
            headings.append(text)
    return headings


def parse_pdf(path: Path) -> dict[str, object]:
    raw_pages: list[str] = []
    page_headings: list[list[str]] = []
    with fitz.open(path) as document:
        for page in document:
            raw_pages.append(page.get_text("text"))
            page_headings.append(extract_headings(page))

    cleaned_pages = clean_text("\f".join(raw_pages)).split("\f")
    page_char_counts = [len(text) for text in raw_pages]
    scanned_count = sum(count < SCANNED_CHAR_LIMIT for count in page_char_counts)
    total_chars = sum(page_char_counts)

    print(f"\n=== {path.name} ===")
    for page_number, (char_count, headings) in enumerate(
        zip(page_char_counts, page_headings), start=1
    ):
        scan_flag = "SCANNED" if char_count < SCANNED_CHAR_LIMIT else "TEXT"
        heading_text = "; ".join(headings) if headings else "None"
        print(
            f"Page {page_number}: {char_count} chars | {scan_flag} "
            f"| Headings: {heading_text}"
        )

    for page_number in (1, 5):
        print(f"\n--- {path.name} | Page {page_number} extract (max 500 chars) ---")
        if page_number <= len(cleaned_pages):
            print(cleaned_pages[page_number - 1][:500] or "[No extractable text]")
        else:
            print(f"[Page unavailable; document has {len(cleaned_pages)} pages]")

    unique_headings = list(dict.fromkeys(
        heading for headings in page_headings for heading in headings
    ))
    return {
        "filename": path.name,
        "page_count": len(raw_pages),
        "total_chars": total_chars,
        "scanned_page_count": scanned_count,
        "sample_headings": unique_headings[:10],
    }


def write_report(results: list[dict[str, object]]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# PDF Parse Demo Report",
        "",
        "Basic PyMuPDF text extraction and heading detection for the policy PDFs.",
        "",
    ]
    for result in results:
        lines.extend(
            [
                f"## {result['filename']}",
                "",
                f"- Page count: {result['page_count']}",
                f"- Total extracted characters: {result['total_chars']}",
                f"- Scanned pages (fewer than {SCANNED_CHAR_LIMIT} characters): "
                f"{result['scanned_page_count']}",
                "- Sample headings:",
            ]
        )
        headings = result["sample_headings"]
        if headings:
            lines.extend(f"  - {heading}" for heading in headings)
        else:
            lines.append("  - None detected")
        lines.append("")

    lines.extend(
        [
            "## Manual sample check",
            "",
            "Fill in these rows after visually comparing extraction with each PDF.",
            "",
            "| Filename | Page number | Extracted snippet |",
            "|---|---:|---|",
        ]
    )
    lines.extend(
        f"| {result['filename']} | TBD | TBD (fill after visual review) |"
        for result in results
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf_path", nargs="?", help="Path to one PDF file")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process every PDF in the project's data/raw directory",
    )
    args = parser.parse_args(argv)
    if args.all == bool(args.pdf_path):
        parser.error("provide one PDF path or use --all")

    pdf_paths = sorted(RAW_DIR.glob("*.pdf")) if args.all else [Path(args.pdf_path)]
    if not pdf_paths:
        print(f"Error: no PDF files found in {RAW_DIR}", file=sys.stderr)
        return 1

    results = [parse_pdf(path) for path in pdf_paths]
    write_report(results)
    print(f"\nReport written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
