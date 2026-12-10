from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_timestamp(value: str) -> float:
    text = value.strip()
    try:
        return float(text)
    except ValueError:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()


def query_range(
    prometheus_url: str,
    promql: str,
    start_ts: float,
    end_ts: float,
    step: str = "5s",
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "query": promql,
            "start": f"{start_ts:.3f}",
            "end": f"{end_ts:.3f}",
            "step": step,
        }
    )
    url = f"{prometheus_url.rstrip('/')}/api/v1/query_range?{params}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed ({promql}): {payload}")
    data = payload.get("data", {})
    if data.get("resultType") != "matrix":
        return []
    return data.get("result", [])


def extract_service_name(metric: dict[str, str]) -> str:
    for key in (
        "com_docker_compose_service",
        "container_label_com_docker_compose_service",
        "service",
        "name",
        "container",
        "instance",
    ):
        val = metric.get(key)
        if val:
            return val.lstrip("/")
    return "unknown"


def summarize_series_by_service(
    series_list: list[dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    agg: dict[str, dict[str, float]] = {}
    for item in series_list:
        metric = item.get("metric", {})
        svc = extract_service_name(metric)
        values = item.get("values", [])
        nums: list[float] = []
        for pair in values:
            if not isinstance(pair, list) or len(pair) < 2:
                continue
            try:
                v = float(pair[1])
            except (TypeError, ValueError):
                continue
            if v == v and v not in (float("inf"), float("-inf")):
                nums.append(v)
        if not nums:
            continue
        series_avg = sum(nums) / len(nums)
        series_peak = max(nums)
        entry = agg.setdefault(svc, {"avg_sum": 0.0, "peak_max": 0.0})
        entry["avg_sum"] += series_avg
        if series_peak > entry["peak_max"]:
            entry["peak_max"] = series_peak

    return {
        svc: (vals["avg_sum"], vals["peak_max"])
        for svc, vals in sorted(agg.items())
    }


def collect_resource_rows(
    prometheus_url: str,
    start_ts: float,
    end_ts: float,
    step: str = "5s",
    rate_window: str = "15s",
    replicas: int | None = None,
    users: int | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    cpu_promql = (
        f'sum(rate(container_cpu_usage_seconds_total{{name=~".+"}}[{rate_window}])) '
        f"by (name, container_label_com_docker_compose_service)"
    )
    mem_promql = (
        'sum(container_memory_working_set_bytes{name=~".+"}) '
        "by (name, container_label_com_docker_compose_service)"
    )

    cpu_series = query_range(prometheus_url, cpu_promql, start_ts, end_ts, step=step, timeout=timeout)
    mem_series = query_range(prometheus_url, mem_promql, start_ts, end_ts, step=step, timeout=timeout)
    if not mem_series:
        fallback_promql = (
            'sum(container_memory_usage_bytes{name=~".+"}) '
            "by (name, container_label_com_docker_compose_service)"
        )
        mem_series = query_range(
            prometheus_url, fallback_promql, start_ts, end_ts, step=step, timeout=timeout
        )

    cpu_stats = summarize_series_by_service(cpu_series)
    mem_stats = summarize_series_by_service(mem_series)
    services = sorted(set(cpu_stats.keys()) | set(mem_stats.keys()))

    rows: list[dict[str, Any]] = []
    for svc in services:
        cpu_avg, cpu_peak = cpu_stats.get(svc, (0.0, 0.0))
        mem_avg_b, mem_peak_b = mem_stats.get(svc, (0.0, 0.0))
        rows.append(
            {
                "service": svc,
                "replicas": "" if replicas is None else replicas,
                "users": "" if users is None else users,
                "start_ts": f"{start_ts:.3f}",
                "end_ts": f"{end_ts:.3f}",
                "cpu_avg_cores": f"{cpu_avg:.6f}",
                "cpu_peak_cores": f"{cpu_peak:.6f}",
                "mem_avg_bytes": f"{mem_avg_b:.2f}",
                "mem_peak_bytes": f"{mem_peak_b:.2f}",
                "mem_avg_mib": f"{mem_avg_b / (1024 * 1024):.2f}",
                "mem_peak_mib": f"{mem_peak_b / (1024 * 1024):.2f}",
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "service",
        "replicas",
        "users",
        "start_ts",
        "end_ts",
        "cpu_avg_cores",
        "cpu_peak_cores",
        "mem_avg_bytes",
        "mem_peak_bytes",
        "mem_avg_mib",
        "mem_peak_mib",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect average and peak container CPU and memory per service from Prometheus."
    )
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090", help="Prometheus base URL")
    parser.add_argument("--start", required=True, help="Window start (ISO-8601 or unix epoch seconds)")
    parser.add_argument("--end", help="Window end (ISO-8601 or unix epoch seconds)")
    parser.add_argument("--duration", type=float, help="Window duration in seconds (used if --end is omitted)")
    parser.add_argument("--step", default="5s", help="Query range step interval (default: 5s)")
    parser.add_argument("--rate-window", default="15s", help="Prometheus rate window (default: 15s)")
    parser.add_argument("--replicas", type=int, default=2, help="Replica count R for output filename/metadata")
    parser.add_argument("--users", type=int, default=10, help="Concurrent user count U for output filename/metadata")
    parser.add_argument("--output", help="Output CSV path (default: loadtest/results/resources_r{R}_u{U}.csv)")
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP timeout in seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    start_ts = parse_timestamp(args.start)
    if args.end is not None:
        end_ts = parse_timestamp(args.end)
    elif args.duration is not None:
        end_ts = start_ts + args.duration
    else:
        parser.error("Provide either --end or --duration.")

    if end_ts < start_ts:
        parser.error("--end must be greater than or equal to --start.")

    out_path = (
        Path(args.output)
        if args.output
        else Path("loadtest/results") / f"resources_r{args.replicas}_u{args.users}.csv"
    )

    try:
        rows = collect_resource_rows(
            prometheus_url=args.prometheus_url,
            start_ts=start_ts,
            end_ts=end_ts,
            step=args.step,
            rate_window=args.rate_window,
            replicas=args.replicas,
            users=args.users,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"Error collecting resources from Prometheus: {exc}", file=sys.stderr)
        return 1

    write_csv(rows, out_path)
    print(f"Wrote {len(rows)} service rows to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
