from __future__ import annotations

import argparse
import re
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd


PALETTE = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2"]


def _infer_users(csv_path: Path, hist_df: pd.DataFrame | None) -> int | None:
    if hist_df is not None and not hist_df.empty and "User Count" in hist_df.columns:
        u_vals = pd.to_numeric(hist_df["User Count"], errors="coerce").dropna()
        if not u_vals.empty and float(u_vals.max()) > 0:
            return int(round(float(u_vals.max())))
    m = re.search(r"_u(\d+)", csv_path.stem)
    if m:
        return int(m.group(1))
    return None


def load_user_sweep_metrics(results_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stats_path in sorted(results_dir.glob("*_stats.csv")):
        df = pd.read_csv(stats_path)
        if df.empty or "Name" not in df.columns:
            continue
        agg = df[df["Name"] == "Aggregated"]
        if agg.empty:
            continue
        rec = agg.iloc[0]

        hist_path = results_dir / stats_path.name.replace("_stats.csv", "_stats_history.csv")
        hist_df = pd.read_csv(hist_path) if hist_path.exists() else None
        users = _infer_users(stats_path, hist_df)
        if users is None:
            continue

        req_count = float(pd.to_numeric(rec.get("Request Count", 0), errors="coerce") or 0.0)
        fail_count = float(pd.to_numeric(rec.get("Failure Count", 0), errors="coerce") or 0.0)
        avg_ms = float(pd.to_numeric(rec.get("Average Response Time", 0), errors="coerce") or 0.0)
        p95_ms = float(pd.to_numeric(rec.get("95%", 0), errors="coerce") or 0.0)
        rps = float(pd.to_numeric(rec.get("Requests/s", 0), errors="coerce") or 0.0)

        if hist_df is not None and not hist_df.empty and "Name" in hist_df.columns:
            h_agg = hist_df[hist_df["Name"] == "Aggregated"].copy()
            if not h_agg.empty:
                h_rps = pd.to_numeric(h_agg.get("Requests/s", 0), errors="coerce").dropna()
                if not h_rps.empty and float(h_rps.max()) > 0:
                    rps = float(h_rps.max())
                h_tot_req = pd.to_numeric(h_agg.get("Total Request Count", req_count), errors="coerce").dropna()
                h_tot_fail = pd.to_numeric(h_agg.get("Total Failure Count", fail_count), errors="coerce").dropna()
                if not h_tot_req.empty and float(h_tot_req.max()) > 0:
                    req_count = float(h_tot_req.max())
                if not h_tot_fail.empty:
                    fail_count = float(h_tot_fail.max())
                h_avg = pd.to_numeric(h_agg.get("Total Average Response Time", avg_ms), errors="coerce").dropna()
                if not h_avg.empty and float(h_avg.iloc[-1]) > 0:
                    avg_ms = float(h_avg.iloc[-1])

        err_pct = (fail_count / req_count * 100.0) if req_count > 0 else 0.0
        rows.append(
            {
                "run": stats_path.stem.replace("_stats", ""),
                "users": users,
                "throughput_rps": rps,
                "avg_latency_ms": avg_ms,
                "p95_latency_ms": p95_ms,
                "error_rate_pct": err_pct,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["run", "users", "throughput_rps", "avg_latency_ms", "p95_latency_ms", "error_rate_pct"]
        )
    out = pd.DataFrame(rows).sort_values(["users", "run"]).reset_index(drop=True)
    return out


def load_resource_metrics(results_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for res_path in sorted(results_dir.glob("resources_*.csv")):
        df = pd.read_csv(res_path)
        if df.empty or "service" not in df.columns:
            continue
        if "replicas" not in df.columns:
            m = re.search(r"_r(\d+)", res_path.stem)
            df["replicas"] = int(m.group(1)) if m else 1
        df["replicas"] = pd.to_numeric(df["replicas"], errors="coerce")
        df["cpu_avg_cores"] = pd.to_numeric(df.get("cpu_avg_cores", 0), errors="coerce").fillna(0.0)
        df["cpu_peak_cores"] = pd.to_numeric(df.get("cpu_peak_cores", 0), errors="coerce").fillna(0.0)
        df["mem_avg_mib"] = pd.to_numeric(df.get("mem_avg_mib", 0), errors="coerce").fillna(0.0)
        df["mem_peak_mib"] = pd.to_numeric(df.get("mem_peak_mib", 0), errors="coerce").fillna(0.0)
        df["source_file"] = res_path.name
        frames.append(df.dropna(subset=["replicas"]))

    if not frames:
        return pd.DataFrame(
            columns=["service", "replicas", "cpu_avg_cores", "cpu_peak_cores", "mem_avg_mib", "mem_peak_mib"]
        )
    combined = pd.concat(frames, ignore_index=True)
    combined["replicas"] = combined["replicas"].astype(int)
    return combined.groupby(["replicas", "service"], as_index=False)[
        ["cpu_avg_cores", "cpu_peak_cores", "mem_avg_mib", "mem_peak_mib"]
    ].mean()


def _svg_line_panel(
    parent: ET.Element,
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    x_label: str,
    y_label: str,
    series_list: list[tuple[str, list[float], list[float], str]],
) -> None:
    panel = ET.SubElement(parent, "g")
    ET.SubElement(
        panel,
        "rect",
        x=f"{x0:.1f}",
        y=f"{y0:.1f}",
        width=f"{w:.1f}",
        height=f"{h:.1f}",
        rx="8",
        fill="#ffffff",
        stroke="#cbd5e1",
        **{"stroke-width": "1.2"},
    )
    t_el = ET.SubElement(
        panel,
        "text",
        x=f"{x0 + w / 2:.1f}",
        y=f"{y0 + 24:.1f}",
        **{"text-anchor": "middle", "font-size": "15", "font-weight": "700", "fill": "#0f172a", "font-family": "Arial, sans-serif"},
    )
    t_el.text = title

    pad_l, pad_r, pad_t, pad_b = 64.0, 24.0, 44.0, 48.0
    px0 = x0 + pad_l
    py0 = y0 + pad_t
    pw = max(10.0, w - pad_l - pad_r)
    ph = max(10.0, h - pad_t - pad_b)

    all_x = [xv for _, xs, _, _ in series_list for xv in xs]
    all_y = [yv for _, _, ys, _ in series_list for yv in ys]
    x_min = float(min(all_x)) if all_x else 0.0
    x_max = float(max(all_x)) if all_x else 1.0
    if x_max <= x_min:
        x_max = x_min + 1.0

    y_min = 0.0
    raw_y_max = float(max(all_y)) if all_y else 1.0
    y_max = raw_y_max * 1.15 if raw_y_max > 0 else 1.0

    for i in range(5):
        frac = i / 4.0
        gy = py0 + ph * (1.0 - frac)
        val = y_min + (y_max - y_min) * frac
        ET.SubElement(
            panel,
            "line",
            x1=f"{px0:.1f}",
            y1=f"{gy:.1f}",
            x2=f"{px0 + pw:.1f}",
            y2=f"{gy:.1f}",
            stroke="#e2e8f0",
            **{"stroke-width": "1", "stroke-dasharray": "3,3"},
        )
        lbl = ET.SubElement(
            panel,
            "text",
            x=f"{px0 - 8:.1f}",
            y=f"{gy + 4:.1f}",
            **{"text-anchor": "end", "font-size": "11", "fill": "#475569", "font-family": "Arial, sans-serif"},
        )
        lbl.text = f"{val:.1f}"

    ET.SubElement(
        panel,
        "line",
        x1=f"{px0:.1f}",
        y1=f"{py0 + ph:.1f}",
        x2=f"{px0 + pw:.1f}",
        y2=f"{py0 + ph:.1f}",
        stroke="#64748b",
        **{"stroke-width": "1.2"},
    )
    ET.SubElement(
        panel,
        "line",
        x1=f"{px0:.1f}",
        y1=f"{py0:.1f}",
        x2=f"{px0:.1f}",
        y2=f"{py0 + ph:.1f}",
        stroke="#64748b",
        **{"stroke-width": "1.2"},
    )

    unique_x = sorted(set(all_x))
    for xv in unique_x:
        sx = px0 + ((xv - x_min) / (x_max - x_min)) * pw
        xt = ET.SubElement(
            panel,
            "text",
            x=f"{sx:.1f}",
            y=f"{py0 + ph + 16:.1f}",
            **{"text-anchor": "middle", "font-size": "11", "fill": "#475569", "font-family": "Arial, sans-serif"},
        )
        xt.text = f"{int(xv)}" if float(xv).is_integer() else f"{xv:.1f}"

    xl_el = ET.SubElement(
        panel,
        "text",
        x=f"{px0 + pw / 2:.1f}",
        y=f"{y0 + h - 8:.1f}",
        **{"text-anchor": "middle", "font-size": "12", "font-weight": "600", "fill": "#334155", "font-family": "Arial, sans-serif"},
    )
    xl_el.text = x_label

    yl_el = ET.SubElement(
        panel,
        "text",
        x=f"{x0 + 16:.1f}",
        y=f"{py0 + ph / 2:.1f}",
        transform=f"rotate(-90 {x0 + 16:.1f} {py0 + ph / 2:.1f})",
        **{"text-anchor": "middle", "font-size": "12", "font-weight": "600", "fill": "#334155", "font-family": "Arial, sans-serif"},
    )
    yl_el.text = y_label

    leg_x = px0 + 10.0
    leg_y = py0 + 10.0
    for name, xs, ys, color in series_list:
        pairs = sorted(zip(xs, ys), key=lambda p: p[0])
        pts: list[str] = []
        for xv, yv in pairs:
            sx = px0 + ((xv - x_min) / (x_max - x_min)) * pw
            sy = py0 + ph - ((yv - y_min) / (y_max - y_min)) * ph
            pts.append(f"{sx:.1f},{sy:.1f}")
            ET.SubElement(panel, "circle", cx=f"{sx:.1f}", cy=f"{sy:.1f}", r="4", fill=color)
        if len(pts) >= 2:
            ET.SubElement(
                panel,
                "polyline",
                fill="none",
                stroke=color,
                points=" ".join(pts),
                **{"stroke-width": "2.4"},
            )
        ET.SubElement(panel, "line", x1=f"{leg_x:.1f}", y1=f"{leg_y:.1f}", x2=f"{leg_x + 14:.1f}", y2=f"{leg_y:.1f}", stroke=color, **{"stroke-width": "2.4"})
        lt = ET.SubElement(
            panel,
            "text",
            x=f"{leg_x + 19:.1f}",
            y=f"{leg_y + 4:.1f}",
            **{"font-size": "11", "fill": "#1e293b", "font-family": "Arial, sans-serif"},
        )
        lt.text = name
        leg_y += 16.0


def _write_svg(root: ET.Element, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


def render_charts(results_dir: Path, figures_dir: Path) -> list[Path]:
    sweep_df = load_user_sweep_metrics(results_dir)
    res_df = load_resource_metrics(results_dir)
    created: list[Path] = []

    # 1. Throughput vs. users
    svg1 = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="840", height="460", viewBox="0 0 840 460")
    ET.SubElement(svg1, "rect", x="0", y="0", width="840", height="460", fill="#f8fafc")
    xs_u = sweep_df["users"].astype(float).tolist() if not sweep_df.empty else [0.0]
    ys_rps = sweep_df["throughput_rps"].astype(float).tolist() if not sweep_df.empty else [0.0]
    _svg_line_panel(
        svg1, 20, 20, 800, 420,
        title="Throughput vs. Concurrent Users",
        x_label="Concurrent Users",
        y_label="Throughput (req/s)",
        series_list=[("Aggregated Req/s", xs_u, ys_rps, PALETTE[0])],
    )
    p1 = figures_dir / "throughput_vs_users.svg"
    _write_svg(svg1, p1)
    created.append(p1)

    # 2. Average and P95 latency vs. users
    svg2 = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="840", height="460", viewBox="0 0 840 460")
    ET.SubElement(svg2, "rect", x="0", y="0", width="840", height="460", fill="#f8fafc")
    ys_avg = sweep_df["avg_latency_ms"].astype(float).tolist() if not sweep_df.empty else [0.0]
    ys_p95 = sweep_df["p95_latency_ms"].astype(float).tolist() if not sweep_df.empty else [0.0]
    _svg_line_panel(
        svg2, 20, 20, 800, 420,
        title="Average and P95 Latency vs. Concurrent Users",
        x_label="Concurrent Users",
        y_label="Latency (ms)",
        series_list=[
            ("Average Latency (ms)", xs_u, ys_avg, PALETTE[0]),
            ("P95 Latency (ms)", xs_u, ys_p95, PALETTE[3]),
        ],
    )
    p2 = figures_dir / "latency_vs_users.svg"
    _write_svg(svg2, p2)
    created.append(p2)

    # 3. Error rate vs. users
    svg3 = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="840", height="460", viewBox="0 0 840 460")
    ET.SubElement(svg3, "rect", x="0", y="0", width="840", height="460", fill="#f8fafc")
    ys_err = sweep_df["error_rate_pct"].astype(float).tolist() if not sweep_df.empty else [0.0]
    _svg_line_panel(
        svg3, 20, 20, 800, 420,
        title="Error Rate vs. Concurrent Users",
        x_label="Concurrent Users",
        y_label="Error Rate (%)",
        series_list=[("Error Rate (%)", xs_u, ys_err, PALETTE[3])],
    )
    p3 = figures_dir / "error_rate_vs_users.svg"
    _write_svg(svg3, p3)
    created.append(p3)

    # 4. CPU and Memory vs. Replicas (1, 2, and 4 replica lines)
    svg4 = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1280", height="520", viewBox="0 0 1280 520")
    ET.SubElement(svg4, "rect", x="0", y="0", width="1280", height="520", fill="#f8fafc")

    replica_targets = [1, 2, 4]
    cpu_series: list[tuple[str, list[float], list[float], str]] = []
    mem_series: list[tuple[str, list[float], list[float], str]] = []

    if not res_df.empty:
        services = sorted(res_df["service"].astype(str).unique().tolist())
        for idx, svc in enumerate(services):
            color = PALETTE[idx % len(PALETTE)]
            c_xs: list[float] = []
            c_ys: list[float] = []
            m_ys: list[float] = []
            for r in replica_targets:
                sub = res_df[(res_df["service"] == svc) & (res_df["replicas"] == r)]
                if not sub.empty:
                    c_xs.append(float(r))
                    c_ys.append(float(sub["cpu_avg_cores"].mean()))
                    m_ys.append(float(sub["mem_avg_mib"].mean()))
            if c_xs:
                cpu_series.append((f"{svc} (r={','.join(str(int(x)) for x in c_xs)})", c_xs, c_ys, color))
                mem_series.append((f"{svc} (r={','.join(str(int(x)) for x in c_xs)})", c_xs, m_ys, color))

    if not cpu_series:
        cpu_series = [("none", [1.0, 2.0, 4.0], [0.0, 0.0, 0.0], PALETTE[0])]
    if not mem_series:
        mem_series = [("none", [1.0, 2.0, 4.0], [0.0, 0.0, 0.0], PALETTE[1])]

    _svg_line_panel(
        svg4, 20, 20, 610, 480,
        title="Average CPU vs. Replicas (1, 2, 4)",
        x_label="Replicas",
        y_label="Avg CPU (cores)",
        series_list=cpu_series,
    )
    _svg_line_panel(
        svg4, 650, 20, 610, 480,
        title="Average Memory vs. Replicas (1, 2, 4)",
        x_label="Replicas",
        y_label="Avg Memory (MiB)",
        series_list=mem_series,
    )
    p4 = figures_dir / "resources_vs_replicas.svg"
    _write_svg(svg4, p4)
    created.append(p4)

    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate loadtest charts into docs/figures strictly from CSV outputs.")
    parser.add_argument("--results-dir", default="loadtest/results", help="Directory containing CSV outputs")
    parser.add_argument("--figures-dir", default="docs/figures", help="Output directory for generated charts")
    args = parser.parse_args(argv)

    created = render_charts(Path(args.results_dir), Path(args.figures_dir))
    for p in created:
        print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
