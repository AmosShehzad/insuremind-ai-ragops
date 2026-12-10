from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import httpx
import numpy as np

ABSTAIN_CATEGORIES = {"unanswerable", "irrelevant"}


def generate_svg(
    ans_scores: list[float],
    abs_scores: list[float],
    tau_sweep: list[dict],
    best_tau: float,
    out_svg: Path,
) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0.0, 1.0, 21)  # 0.05 step
    ans_hist, _ = np.histogram(ans_scores, bins=bins)
    abs_hist, _ = np.histogram(abs_scores, bins=bins)
    max_y = max(1, int(max(ans_hist.max(initial=0), abs_hist.max(initial=0))))

    width, height = 880, 440
    pad_l, pad_r, pad_t, pad_b = 70, 40, 55, 70
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="70" y="28" font-family="Arial, sans-serif" font-size="16" font-weight="bold" fill="#111827">Max Retrieval Score Distribution (Answerable vs. Unanswerable/Irrelevant)</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>',
    ]

    for y_val in range(0, max_y + 1, max(1, max_y // 5)):
        y_pos = pad_t + plot_h - (y_val / max_y) * plot_h
        parts.append(f'<line x1="{pad_l}" y1="{y_pos:.1f}" x2="{pad_l + plot_w}" y2="{y_pos:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 10}" y="{y_pos + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">{y_val}</text>')

    bar_w = plot_w / (len(bins) - 1)
    for i in range(len(bins) - 1):
        x0 = pad_l + i * bar_w
        h_ans = (ans_hist[i] / max_y) * plot_h
        h_abs = (abs_hist[i] / max_y) * plot_h
        if h_ans > 0:
            parts.append(f'<rect x="{x0 + 2:.1f}" y="{pad_t + plot_h - h_ans:.1f}" width="{bar_w * 0.44:.1f}" height="{h_ans:.1f}" fill="#2563eb" opacity="0.8"/>')
        if h_abs > 0:
            parts.append(f'<rect x="{x0 + bar_w * 0.50:.1f}" y="{pad_t + plot_h - h_abs:.1f}" width="{bar_w * 0.44:.1f}" height="{h_abs:.1f}" fill="#dc2626" opacity="0.8"/>')
        if i % 2 == 0:
            lbl = f"{bins[i]:.1f}"
            parts.append(f'<text x="{x0 + bar_w / 2:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">{lbl}</text>')

    tau_x = pad_l + best_tau * plot_w
    parts.append(f'<line x1="{tau_x:.1f}" y1="{pad_t}" x2="{tau_x:.1f}" y2="{pad_t + plot_h}" stroke="#059669" stroke-width="2" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{tau_x + 6:.1f}" y="{pad_t + 16}" font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="#059669">TAU={best_tau:.2f}</text>')

    parts.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 18}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#111827">Top-1 Cosine Similarity Score (max_score)</text>')
    parts.append(f'<rect x="{width - 250}" y="14" width="12" height="12" fill="#2563eb"/><text x="{width - 233}" y="25" font-family="Arial, sans-serif" font-size="11" fill="#111827">Answerable</text>')
    parts.append(f'<rect x="{width - 155}" y="14" width="12" height="12" fill="#dc2626"/><text x="{width - 138}" y="25" font-family="Arial, sans-serif" font-size="11" fill="#111827">Abstain (Unans/Irrel)</text>')
    parts.append("</svg>")
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune retrieval similarity threshold TAU.")
    parser.add_argument("--dataset", default="eval/dataset.jsonl")
    parser.add_argument("--retrieval-url", default="http://127.0.0.1:8002")
    parser.add_argument("--collection", default="policies_c512_o10")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-dir", default="docs/evidence/day5")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists() and Path("/app", args.dataset).exists():
        dataset_path = Path("/app", args.dataset)

    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records: list[dict] = []

    with httpx.Client(timeout=30.0) as client:
        for row in rows:
            cat = row.get("category", "")
            is_abstain_target = cat in ABSTAIN_CATEGORIES
            resp = client.post(
                f"{args.retrieval_url}/retrieve",
                json={"query": row["question"], "top_k": args.top_k, "collection": args.collection},
            )
            resp.raise_for_status()
            chunks = resp.json().get("chunks") or []
            scores = [float(c.get("score") or 0.0) for c in chunks]
            max_score = max(scores) if scores else 0.0
            records.append(
                {
                    "id": row.get("id"),
                    "category": cat,
                    "is_abstain_target": is_abstain_target,
                    "max_score": round(max_score, 4),
                    "question": row["question"],
                }
            )

    ans_scores = [r["max_score"] for r in records if not r["is_abstain_target"]]
    abs_scores = [r["max_score"] for r in records if r["is_abstain_target"]]

    candidates = [round(x, 2) for x in np.linspace(0.30, 0.85, 23)]
    sweep: list[dict] = []
    best_entry = None
    best_objective = -1e9

    for tau in candidates:
        false_abstain = sum(1 for s in ans_scores if s < tau)
        true_abstain = sum(1 for s in abs_scores if s >= tau)
        false_abstain_rate = false_abstain / max(1, len(ans_scores))
        true_abstain_rate = true_abstain / max(1, len(abs_scores))
        # Reward true abstentions while penalizing false abstentions on answerable questions
        objective = true_abstain_rate - 2.0 * false_abstain_rate
        entry = {
            "tau": tau,
            "false_abstain_count": false_abstain,
            "answerable_total": len(ans_scores),
            "false_abstain_rate": round(false_abstain_rate, 4),
            "true_abstain_count": true_abstain,
            "abstain_target_total": len(abs_scores),
            "true_abstain_rate": round(true_abstain_rate, 4),
            "objective": round(objective, 4),
        }
        sweep.append(entry)
        if objective > best_objective:
            best_objective = objective
            best_entry = entry

    assert best_entry is not None
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute() and Path("/app", args.out_dir).parent.exists():
        out_dir = Path("/app", args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "tau_scores.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (out_dir / "tau_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep[0].keys()))
        writer.writeheader()
        writer.writerows(sweep)

    generate_svg(ans_scores, abs_scores, sweep, best_entry["tau"], out_dir / "tau_score_distribution.svg")

    print(f"Answerable max_score: min={min(ans_scores):.4f}, median={np.median(ans_scores):.4f}, max={max(ans_scores):.4f}")
    print(f"Abstain-target (unanswerable/irrelevant) max_score: min={min(abs_scores):.4f}, median={np.median(abs_scores):.4f}, max={max(abs_scores):.4f}")
    print("Recommended TAU:", best_entry)


if __name__ == "__main__":
    main()
