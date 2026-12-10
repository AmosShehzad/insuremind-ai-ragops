from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "loadtest" / "results" / "ingestion_scaling.csv"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://127.0.0.1:8004")
    parser.add_argument("--workers", type=int, choices=(1, 2), required=True)
    parser.add_argument("--pattern", default="*.pdf")
    args = parser.parse_args()

    started = time.perf_counter()
    response = requests.post(
        f"{args.host}/ingest/folder",
        json={"pattern": args.pattern},
        timeout=600,
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    payload = response.json()

    documents = sum(
        len(payload.get(bucket, []))
        for bucket in ("indexed", "duplicates", "skipped", "failed")
    )
    chunks = sum(
        int(
            item.get("chunks_indexed")
            or item.get("chunks")
            or item.get("chunk_count")
            or 0
        )
        for bucket in ("indexed", "duplicates", "skipped", "failed")
        for item in payload.get(bucket, [])
        if isinstance(item, dict)
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    exists = OUTPUT.exists()
    with OUTPUT.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "workers",
                "elapsed_seconds",
                "documents",
                "chunks",
                "documents_per_second",
                "chunks_per_second",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "workers": args.workers,
                "elapsed_seconds": round(elapsed, 3),
                "documents": documents,
                "chunks": chunks,
                "documents_per_second": round(documents / elapsed, 3),
                "chunks_per_second": round(chunks / elapsed, 3),
            }
        )
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
