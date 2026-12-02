"""Build document manifests for the PDFs in data/raw."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import fitz


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_DIR = ROOT_DIR / "data"
MANIFEST_PATH = DATA_DIR / "MANIFEST.md"
JSON_PATH = DATA_DIR / "manifest.json"
ERRORS_PATH = DATA_DIR / "manifest_errors.log"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as pdf_file:
        for chunk in iter(lambda: pdf_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_record(path: Path) -> dict[str, object]:
    with fitz.open(path) as document:
        page_count = document.page_count
        scanned_pages = [
            str(page_number)
            for page_number, page in enumerate(document, start=1)
            if not page.get_text("text").strip()
        ]

    downloaded_at = datetime.fromtimestamp(
        path.stat().st_mtime, tz=timezone.utc
    ).isoformat(timespec="seconds")
    notes = (
        f"Scanned pages: {', '.join(scanned_pages)}"
        if scanned_pages
        else "None"
    )
    return {
        "filename": path.name,
        "sha256": sha256_file(path),
        "page_count": page_count,
        "downloaded_at_utc": downloaded_at,
        "source_url": "TBD",
        "notes": notes,
    }


def markdown_table(records: list[dict[str, object]]) -> str:
    lines = [
        "# Insurance Policy Document Manifest",
        "",
        "This file tracks the source documents used by InsureMind AI.",
        "",
        "| Filename | SHA-256 | Page Count | Downloaded At (UTC ISO timestamp) | Source URL | Notes |",
        "|---|---|---:|---|---|---|",
    ]
    for record in records:
        filename = str(record["filename"]).replace("|", r"\|")
        notes = str(record["notes"]).replace("|", r"\|")
        lines.append(
            f"| {filename} | {record['sha256']} | {record['page_count']} "
            f"| {record['downloaded_at_utc']} | {record['source_url']} | {notes} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(RAW_DIR.glob("*.pdf")) if RAW_DIR.is_dir() else []
    records: list[dict[str, object]] = []
    errors: list[str] = []

    for path in pdf_paths:
        try:
            records.append(build_record(path))
        except Exception as error:
            errors.append(f"{path.name}: {type(error).__name__}: {error}")

    MANIFEST_PATH.write_text(markdown_table(records), encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    ERRORS_PATH.write_text(
        "\n".join(errors) + ("\n" if errors else ""),
        encoding="utf-8",
    )

    if not pdf_paths:
        print(f"Error: no PDF files found in {RAW_DIR}", file=sys.stderr)
        return 1
    if errors:
        print(
            f"Skipped {len(errors)} invalid or unreadable PDF(s); "
            f"see {ERRORS_PATH}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
