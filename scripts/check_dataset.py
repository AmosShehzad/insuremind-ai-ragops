from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any


DATASET_PATH = Path(__file__).resolve().parents[1] / "eval" / "dataset.jsonl"
REQUIRED_FIELDS = {
    "id",
    "category",
    "question",
    "reference_answer",
    "source_doc",
    "source_page",
}
ALLOWED_CATEGORIES = (
    "simple_factual",
    "complex_conditional",
    "cross_document",
    "exclusions",
    "unanswerable",
    "irrelevant",
)
CATEGORY_TARGETS = (
    ("simple_factual", 15, "⚠ (Rizwan covers 5 of 15; Amos covers 10)"),
    ("complex_conditional", 10, "⚠ (Amos)"),
    ("cross_document", 10, ""),
    ("exclusions", 5, ""),
    ("unanswerable", 5, ""),
    ("irrelevant", 5, "⚠ (Amos)"),
)
RIZWAN_TARGETS = {
    "simple_factual": 5,
    "cross_document": 10,
    "exclusions": 5,
    "unanswerable": 5,
}
AMOS_TARGETS = {
    "simple_factual": 10,
    "complex_conditional": 10,
    "irrelevant": 5,
}


def _read_rows(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list[str]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    errors: list[str] = []
    try:
        with path.open(encoding="utf-8") as dataset_file:
            for line_number, raw_line in enumerate(dataset_file, start=1):
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
                    continue
                if not isinstance(row, dict):
                    errors.append(f"line {line_number}: each JSONL row must be an object")
                    continue
                rows.append((line_number, row))
    except OSError as exc:
        errors.append(f"cannot read {path}: {exc}")
    return rows, errors


def _validate_rows(
    rows: list[tuple[int, dict[str, Any]]],
) -> tuple[list[str], Counter[str]]:
    errors: list[str] = []
    category_counts: Counter[str] = Counter()
    seen_ids: dict[str, int] = {}

    for line_number, row in rows:
        missing = sorted(REQUIRED_FIELDS - row.keys())
        if missing:
            errors.append(
                f"line {line_number}: missing required field(s): {', '.join(missing)}"
            )

        if "id" in row:
            id_key = json.dumps(row["id"], sort_keys=True, ensure_ascii=False)
            if id_key in seen_ids:
                errors.append(
                    f"line {line_number}: duplicate id {row['id']!r} "
                    f"(first seen on line {seen_ids[id_key]})"
                )
            else:
                seen_ids[id_key] = line_number

        category = row.get("category")
        if category not in ALLOWED_CATEGORIES:
            errors.append(
                f"line {line_number}: invalid category {category!r}; "
                f"allowed: {', '.join(ALLOWED_CATEGORIES)}"
            )
        else:
            category_counts[category] += 1

        for field in ("question",):
            value = row.get(field)
            if field in row and (not isinstance(value, str) or not value.strip()):
                errors.append(f"line {line_number}: {field} must be a non-empty string")

        category = row.get("category")
        source_doc = row.get("source_doc")
        source_page = row.get("source_page")
        if category == "unanswerable":
            if source_doc != "none":
                errors.append(
                    f"line {line_number}: unanswerable rows must use source_doc='none'"
                )
            if (
                not isinstance(source_page, int)
                or isinstance(source_page, bool)
                or source_page != 0
            ):
                errors.append(
                    f"line {line_number}: unanswerable rows must use source_page=0"
                )
            if row.get("reference_answer") != (
                "ABSTAIN - this information is not present in the provided policy documents."
            ):
                errors.append(
                    f"line {line_number}: unanswerable rows must use the required ABSTAIN answer"
                )
        elif category == "irrelevant":
            if source_doc != "none":
                errors.append(
                    f"line {line_number}: irrelevant rows must use source_doc='none'"
                )
            if (
                not isinstance(source_page, int)
                or isinstance(source_page, bool)
                or source_page != 0
            ):
                errors.append(
                    f"line {line_number}: irrelevant rows must use source_page=0"
                )
        else:
            if source_doc == "none":
                errors.append(
                    f"line {line_number}: source_doc='none' is only valid for unanswerable rows"
                )
            if isinstance(source_doc, str):
                source_docs = [name.strip() for name in source_doc.split(",") if name.strip()]
                if not source_docs:
                    errors.append(
                        f"line {line_number}: source_doc must contain a filename"
                    )
            elif isinstance(source_doc, list):
                source_docs = source_doc
                if not source_docs or any(
                    not isinstance(name, str) or not name.strip()
                    for name in source_docs
                ):
                    errors.append(
                        f"line {line_number}: source_doc list must contain non-empty filenames"
                    )
            else:
                source_docs = []
                errors.append(
                    f"line {line_number}: source_doc must be a filename or list of filenames"
                )

            if category == "cross_document":
                if len(source_docs) < 2:
                    errors.append(
                        f"line {line_number}: cross_document rows need at least two source entries"
                    )
                if (
                    not isinstance(source_page, list)
                    or len(source_page) < 2
                    or any(
                        not isinstance(page, int)
                        or isinstance(page, bool)
                        or page <= 0
                        for page in source_page
                    )
                ):
                    errors.append(
                        f"line {line_number}: cross_document source_page must be a list of at least two positive integers"
                    )
                elif len(source_page) != len(source_docs):
                    errors.append(
                        f"line {line_number}: source_doc and source_page lists must have matching lengths"
                    )
            elif (
                not isinstance(source_page, int)
                or isinstance(source_page, bool)
                or source_page <= 0
            ):
                errors.append(
                    f"line {line_number}: source_page must be a positive integer"
                )

        answer = row.get("reference_answer")
        if "reference_answer" in row:
            if not isinstance(answer, str):
                errors.append(f"line {line_number}: reference_answer must be a string")
            elif len(answer.strip()) < 20:
                errors.append(
                    f"line {line_number}: reference_answer must be at least 20 characters"
                )

    return errors, category_counts


def _print_summary(
    rows: list[tuple[int, dict[str, Any]]],
    category_counts: Counter[str],
) -> None:
    print("Category                 | Count | Minimum | Status")
    print("-------------------------|-------|---------|--------")
    for category, minimum, note in CATEGORY_TARGETS:
        count = category_counts[category]
        status = "✅" if count >= minimum else (note or "⚠")
        print(f"{category:<25} | {count:5d} | {minimum:7d} | {status}")
    print("-------------------------|-------|---------|--------")
    print(f"{'TOTAL':<25} | {len(rows):5d} | {50:7d} | (Day 5 combined)")


def main() -> int:
    rows, errors = _read_rows(DATASET_PATH)
    row_errors, category_counts = _validate_rows(rows)
    errors.extend(row_errors)
    _print_summary(rows, category_counts)

    if errors:
        print("\nDataset validation errors:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)

    verified_rows = [
        row for _, row in rows if row.get("verified_by") in {"rizwan", "amos"}
    ]
    rizwan_verified_counts = Counter(
        row.get("category")
        for row in verified_rows
        if row.get("verified_by") == "rizwan"
        if isinstance(row.get("category"), str)
        and row.get("category") in RIZWAN_TARGETS
    )
    amos_verified_counts = Counter(
        row.get("category")
        for row in verified_rows
        if row.get("verified_by") == "amos"
        and isinstance(row.get("category"), str)
        and row.get("category") in AMOS_TARGETS
    )
    ownership_complete = (
        len(rows) == 50
        and len(verified_rows) == 50
        and all(rizwan_verified_counts[category] == target for category, target in RIZWAN_TARGETS.items())
        and all(amos_verified_counts[category] == target for category, target in AMOS_TARGETS.items())
    )

    if not ownership_complete:
        print(
            "\nCombined ownership check is incomplete: expected 50 rows "
            "(Rizwan: 5 simple_factual, 10 cross_document, 5 exclusions, "
            "5 unanswerable; Amos: 10 simple_factual, 10 complex_conditional, "
            "5 irrelevant), with each row verified by its owner; "
            f"found {len(verified_rows)} owner-verified row(s) "
            f"out of {len(rows)} total."
        )

    return 0 if ownership_complete and not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
