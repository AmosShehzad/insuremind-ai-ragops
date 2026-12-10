from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
import httpx

DEFAULT_CONFIGS = {
    "baseline": {"collection": "policies_c512_o10", "top_k": 5},
    "C1": {"collection": "policies_c256_o10", "top_k": 5},
    "C2": {"collection": "policies_c1024_o10", "top_k": 5},
    "O1": {"collection": "policies_c512_o0", "top_k": 5},
    "O2": {"collection": "policies_c512_o20", "top_k": 5},
    "K1": {"collection": "policies_c512_o10", "top_k": 3},
    "K2": {"collection": "policies_c512_o10", "top_k": 8},
}


def load_cache(cache_path: Path) -> dict[tuple[str, str], dict]:
    cache: dict[tuple[str, str], dict] = {}
    if not cache_path.exists():
        return cache
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cfg = str(rec.get("config", ""))
        q = str(rec.get("question", ""))
        if cfg and q and not rec.get("error"):
            cache[(cfg, q)] = rec
    return cache


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def query_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    gateway_url: str,
    config_name: str,
    cfg_params: dict,
    row: dict,
    cache: dict[tuple[str, str], dict],
    results_file: Path,
    cache_file: Path,
    file_lock: asyncio.Lock,
    timeout_s: float,
) -> dict:
    question = row["question"]
    key = (config_name, question)
    if key in cache:
        cached = dict(cache[key])
        cached["config"] = config_name
        cached["cached"] = True
        async with file_lock:
            append_jsonl(results_file, cached)
        return cached

    async with sem:
        t0 = time.perf_counter()
        payload = {
            "question": question,
            "top_k": int(cfg_params["top_k"]),
            "request_id": f"eval-{config_name}-q{row.get('id', '')}",
        }
        try:
            resp = await client.post(f"{gateway_url.rstrip('/')}/query", json=payload, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

            contexts: list[str] = []
            for item in (data.get("citations") or data.get("chunks") or data.get("contexts") or []):
                if isinstance(item, str):
                    contexts.append(item)
                elif isinstance(item, dict):
                    txt = item.get("text") or item.get("content") or item.get("snippet") or item.get("quote") or ""
                    if txt:
                        contexts.append(str(txt))

            record = {
                "id": row.get("id"),
                "category": row.get("category"),
                "config": config_name,
                "collection": cfg_params["collection"],
                "top_k": int(cfg_params["top_k"]),
                "question": question,
                "reference_answer": row.get("reference_answer", ""),
                "source_doc": row.get("source_doc", ""),
                "source_page": row.get("source_page", ""),
                "answer": data.get("answer", ""),
                "contexts": contexts,
                "abstained": bool(data.get("abstained", False)),
                "citations": data.get("citations") or [],
                "client_latency_ms": elapsed_ms,
                "gateway_response": data,
                "cached": False,
            }
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            record = {
                "id": row.get("id"),
                "category": row.get("category"),
                "config": config_name,
                "collection": cfg_params["collection"],
                "top_k": int(cfg_params["top_k"]),
                "question": question,
                "reference_answer": row.get("reference_answer", ""),
                "answer": "",
                "contexts": [],
                "abstained": False,
                "client_latency_ms": elapsed_ms,
                "error": str(exc),
                "cached": False,
            }

    async with file_lock:
        cache[key] = record
        append_jsonl(results_file, record)
        if not record.get("error"):
            append_jsonl(cache_file, record)
    return record


async def run_config(
    gateway_url: str,
    config_name: str,
    cfg_params: dict,
    rows: list[dict],
    results_dir: Path,
    cache_file: Path,
    workers: int,
    timeout_s: float,
) -> list[dict]:
    results_file = results_dir / f"{config_name}.jsonl"
    if results_file.exists():
        results_file.unlink()

    cache = load_cache(cache_file)
    sem = asyncio.Semaphore(workers)
    file_lock = asyncio.Lock()

    async with httpx.AsyncClient() as client:
        tasks = [
            query_one(
                client=client,
                sem=sem,
                gateway_url=gateway_url,
                config_name=config_name,
                cfg_params=cfg_params,
                row=row,
                cache=cache,
                results_file=results_file,
                cache_file=cache_file,
                file_lock=file_lock,
                timeout_s=timeout_s,
            )
            for row in rows
        ]
        return await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R19 RAGOps evaluation against /query.")
    parser.add_argument("--dataset", default="eval/dataset.jsonl")
    parser.add_argument("--gateway-url", default=os.getenv("GATEWAY_URL", "http://localhost:8081"))
    parser.add_argument("--configs", nargs="+", default=["baseline"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--results-dir", default="eval/results")
    parser.add_argument("--cache-file", default="eval/results/cache.jsonl")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results_dir = Path(args.results_dir)
    cache_file = Path(args.cache_file)

    for cfg_name in args.configs:
        if cfg_name not in DEFAULT_CONFIGS:
            raise ValueError(f"Unknown config '{cfg_name}'. Valid: {list(DEFAULT_CONFIGS.keys())}")
        cfg_params = DEFAULT_CONFIGS[cfg_name]
        recs = asyncio.run(
            run_config(
                gateway_url=args.gateway_url,
                config_name=cfg_name,
                cfg_params=cfg_params,
                rows=rows,
                results_dir=results_dir,
                cache_file=cache_file,
                workers=args.workers,
                timeout_s=args.timeout,
            )
        )
        errors = sum(1 for r in recs if r.get("error"))
        cached = sum(1 for r in recs if r.get("cached"))
        abstained = sum(1 for r in recs if r.get("abstained"))
        print(
            f"[{cfg_name}] total={len(recs)} errors={errors} cached={cached} abstained={abstained} -> {results_dir / f'{cfg_name}.jsonl'}"
        )


if __name__ == "__main__":
    main()
