from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "loadtest" / "results"
FIGURES = ROOT / "docs" / "figures"


def load_locust_stats() -> list[dict]:
    rows = []
    for path in sorted(RESULTS.glob("r*_u*_stats.csv")):
        name = path.stem.replace("_stats", "")
        replica_part, user_part = name.split("_")
        replicas = int(replica_part[1:])
        users = int(user_part[1:])
        with path.open(newline="", encoding="utf-8") as handle:
            data = list(csv.DictReader(handle))
        aggregate = next(
            (row for row in data if row.get("Name") == "Aggregated"),
            None,
        )
        if aggregate is None:
            continue
        request_count = float(aggregate.get("Request Count", 0) or 0)
        failure_count = float(aggregate.get("Failure Count", 0) or 0)
        p95 = aggregate.get("95%")
        if p95 is None:
            p95 = aggregate.get("95%ile", 0)
        rows.append(
            {
                "replicas": replicas,
                "users": users,
                "requests_per_second": float(
                    aggregate.get("Requests/s", 0) or 0
                ),
                "average_ms": float(
                    aggregate.get("Average Response Time", 0) or 0
                ),
                "p95_ms": float(p95 or 0),
                "fail_ratio": failure_count / max(request_count, 1),
            }
        )
    return rows


def line_graph(
    rows: list[dict],
    y_column: str,
    title: str,
    y_label: str,
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    for replicas in (1, 2, 4):
        points = sorted(
            (row["users"], row[y_column])
            for row in rows
            if row["replicas"] == replicas
        )
        if points:
            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                marker="o",
                label=f"{replicas} replicas",
            )
    axis.set_title(title)
    axis.set_xlabel("Concurrent users")
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def resource_graphs() -> None:
    rows = []
    for path in sorted(RESULTS.glob("resources_r*_u*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        return

    grouped: dict[int, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in rows:
        replicas = int(row["replicas"])
        service = row["service"]
        grouped[replicas][service]["cpu"].append(
            float(row["average_cpu_percent"])
        )
        grouped[replicas][service]["memory"].append(
            float(row["average_memory_mb"])
        )

    for replicas in (1, 2, 4):
        services = sorted(grouped[replicas])
        if not services:
            continue
        cpu = [
            sum(grouped[replicas][service]["cpu"])
            / len(grouped[replicas][service]["cpu"])
            for service in services
        ]
        memory = [
            sum(grouped[replicas][service]["memory"])
            / len(grouped[replicas][service]["memory"])
            for service in services
        ]

        fig, axis = plt.subplots(figsize=(10, 5))
        axis.bar(services, cpu)
        axis.set_title(f"Average CPU usage - {replicas} replicas")
        axis.set_ylabel("CPU percent")
        axis.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(FIGURES / f"cpu_replicas_{replicas}.png", dpi=150)
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(10, 5))
        axis.bar(services, memory)
        axis.set_title(f"Average Memory usage - {replicas} replicas")
        axis.set_ylabel("Memory (MB)")
        axis.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(FIGURES / f"memory_replicas_{replicas}.png", dpi=150)
        plt.close(fig)


def ingestion_graph() -> None:
    path = RESULTS / "ingestion_scaling.csv"
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return

    workers = [int(row["workers"]) for row in rows]
    documents = [float(row["documents_per_second"]) for row in rows]
    chunks = [float(row["chunks_per_second"]) for row in rows]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(workers, documents, marker="o", label="Documents/second")
    axis.plot(workers, chunks, marker="o", label="Chunks/second")
    axis.set_title("Ingestion Worker Scaling")
    axis.set_xlabel("Ingestion workers")
    axis.set_ylabel("Throughput")
    axis.set_xticks(sorted(set(workers)))
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "ingestion_scaling.png", dpi=150)
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = load_locust_stats()
    if not rows:
        raise SystemExit("No Locust stats CSV files found")

    line_graph(
        rows,
        "requests_per_second",
        "Throughput vs Users",
        "Requests/second",
        FIGURES / "throughput_vs_users.png",
    )
    line_graph(
        rows,
        "average_ms",
        "Average Latency vs Users",
        "Average latency (ms)",
        FIGURES / "average_latency_vs_users.png",
    )
    line_graph(
        rows,
        "p95_ms",
        "P95 Latency vs Users",
        "P95 latency (ms)",
        FIGURES / "p95_latency_vs_users.png",
    )
    line_graph(
        rows,
        "fail_ratio",
        "Error Rate vs Users",
        "Failure ratio",
        FIGURES / "error_rate_vs_users.png",
    )
    resource_graphs()
    ingestion_graph()
    print(f"Generated graphs in {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
