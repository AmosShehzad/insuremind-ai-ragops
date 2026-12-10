from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "loadtest" / "results"
REPLICAS = (1, 2, 4)
USERS = (1, 10, 25, 50, 100)


def check_stats(path: Path) -> list[str]:
    errors = []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    aggregate = next(
        (row for row in rows if row.get("Name") == "Aggregated"),
        None,
    )
    if aggregate is None:
        return [f"{path.name}: missing Aggregated row"]
    required_fields = ("Request Count", "Average Response Time", "Requests/s")
    for field in required_fields:
        if field not in aggregate:
            errors.append(f"{path.name}: missing column {field}")
    if "95%" not in aggregate and "95%ile" not in aggregate:
        errors.append(f"{path.name}: missing P95 column")
    if aggregate.get("Failure Count") is None:
        errors.append(f"{path.name}: missing Failure Count")
    return errors


def main() -> int:
    errors = []
    for replicas in REPLICAS:
        for users in USERS:
            prefix = f"r{replicas}_u{users}"
            stats = RESULTS / f"{prefix}_stats.csv"
            resources = RESULTS / f"resources_{prefix}.csv"
            if not stats.exists():
                errors.append(f"missing {stats}")
            else:
                errors.extend(check_stats(stats))
                with stats.open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                aggregate = next(
                    (row for row in rows if row.get("Name") == "Aggregated"),
                    None,
                )
                if (
                    aggregate
                    and replicas == 1
                    and users == 1
                    and int(float(aggregate.get("Failure Count", 0) or 0)) != 0
                ):
                    errors.append("baseline r1_u1 has non-zero failures")
            if not resources.exists():
                errors.append(f"missing {resources}")
    if errors:
        print("\n".join(errors))
        return 1
    print("Validated 15 load-test cells and resource CSVs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
