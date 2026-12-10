from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import Iterable

import requests


PROMETHEUS_URL = "http://127.0.0.1:9090"
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "loadtest" / "results"
SERVICES = (
    "gateway",
    "embedding",
    "retrieval",
    "generation",
    "ingestion",
    "mock-llm",
)


def utc_timestamp(value: str) -> float:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").timestamp()


def query_range(query: str, started: float, ended: float) -> list[dict]:
    response = requests.get(
        f"{PROMETHEUS_URL}/api/v1/query_range",
        params={
            "query": query,
            "start": started,
            "end": ended,
            "step": "15",
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(payload)
    return payload["data"]["result"]


def summarize(values: Iterable[float]) -> tuple[float, float]:
    points = [value for value in values if value == value]
    if not points:
        return 0.0, 0.0
    return sum(points) / len(points), max(points)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--users", type=int, required=True)
    parser.add_argument("--started", required=True)
    parser.add_argument("--ended", required=True)
    args = parser.parse_args()

    started = utc_timestamp(args.started)
    ended = utc_timestamp(args.ended)
    output = OUTPUT_DIR / f"resources_r{args.replicas}_u{args.users}.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cpu_query = (
        'sum by (container_label_com_docker_compose_service) ('
        'rate(container_cpu_usage_seconds_total{'
        'container_label_com_docker_compose_project=~".+"'
        '}[1m]) * 100)'
    )
    memory_query = (
        'sum by (container_label_com_docker_compose_service) ('
        'container_memory_usage_bytes{'
        'container_label_com_docker_compose_project=~".+"'
        '} / 1024 / 1024)'
    )

    cpu_results = query_range(cpu_query, started, ended)
    memory_results = query_range(memory_query, started, ended)
    cpu_by_service = {
        item["metric"].get(
            "container_label_com_docker_compose_service",
            "",
        ): [
            float(point[1]) for point in item["values"]
        ]
        for item in cpu_results
    }
    memory_by_service = {
        item["metric"].get(
            "container_label_com_docker_compose_service",
            "",
        ): [
            float(point[1]) for point in item["values"]
        ]
        for item in memory_results
    }

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "replicas",
                "users",
                "service",
                "average_cpu_percent",
                "peak_cpu_percent",
                "average_memory_mb",
                "peak_memory_mb",
            ],
        )
        writer.writeheader()
        for service in SERVICES:
            average_cpu, peak_cpu = summarize(cpu_by_service.get(service, []))
            average_memory, peak_memory = summarize(
                memory_by_service.get(service, [])
            )
            writer.writerow(
                {
                    "replicas": args.replicas,
                    "users": args.users,
                    "service": service,
                    "average_cpu_percent": round(average_cpu, 3),
                    "peak_cpu_percent": round(peak_cpu, 3),
                    "average_memory_mb": round(average_memory, 3),
                    "peak_memory_mb": round(peak_memory, 3),
                }
            )

    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
