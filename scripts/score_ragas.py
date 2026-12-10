from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time

from fastembed import TextEmbedding
import instructor
from openai import AsyncOpenAI
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)


class FastEmbedRagasEmbeddings(BaseRagasEmbedding):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        super().__init__()
        self._model = TextEmbedding(model_name=model_name)

    def embed_texts(self, texts: list[str], **kwargs: object) -> list[list[float]]:
        if not texts:
            return []
        return [[float(x) for x in vec] for vec in self._model.embed(list(texts))]

    async def aembed_texts(self, texts: list[str], **kwargs: object) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_texts, texts)

    def embed_text(self, text: str, **kwargs: object) -> list[float]:
        vecs = self.embed_texts([text])
        return vecs[0] if vecs else []

    async def aembed_text(self, text: str, **kwargs: object) -> list[float]:
        vecs = await self.aembed_texts([text])
        return vecs[0] if vecs else []


def _extract_score(result: object) -> float | None:
    if result is None:
        return None
    if isinstance(result, (int, float)):
        val = float(result)
        return None if math.isnan(val) else val
    for attr in ("value", "score", "result"):
        if hasattr(result, attr):
            raw = getattr(result, attr)
            if isinstance(raw, (int, float)):
                val = float(raw)
                return None if math.isnan(val) else val
    return None


def _build_metrics(llm: object, embeddings: BaseRagasEmbedding) -> dict[str, object]:
    metric_classes = {
        "faithfulness": Faithfulness,
        "answer_relevancy": AnswerRelevancy,
        "context_precision": ContextPrecision,
        "context_recall": ContextRecall,
        "answer_correctness": AnswerCorrectness,
    }
    instances: dict[str, object] = {}
    for name, cls in metric_classes.items():
        params = inspect.signature(cls.__init__).parameters
        kwargs: dict[str, object] = {}
        if "llm" in params:
            kwargs["llm"] = llm
        if "embeddings" in params:
            kwargs["embeddings"] = embeddings
        elif "embedding" in params:
            kwargs["embedding"] = embeddings
        instances[name] = cls(**kwargs)
    return instances


def _parse_retry_after_seconds(msg: str) -> float | None:
    m_sec = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s(?!m)", msg, re.IGNORECASE)
    if m_sec:
        return float(m_sec.group(1))
    m_ms = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*ms", msg, re.IGNORECASE)
    if m_ms:
        return float(m_ms.group(1)) / 1000.0
    return None


def _is_tpd_limit(msg: str) -> bool:
    low = msg.lower()
    return ("tokens per day" in low or "tpd" in low) and "429" in low


def _is_rate_limit(msg: str) -> bool:
    low = msg.lower()
    return "429" in low or "rate limit" in low or "ratelimit" in low


def _is_not_found(msg: str) -> bool:
    low = msg.lower()
    return "404" in low or "notfounderror" in low or "does not exist" in low


def _cap_text(text: str, max_chars: int) -> str:
    s = str(text or "").strip()
    if max_chars > 0 and len(s) > max_chars:
        return s[:max_chars] + "..."
    return s


def _extract_contexts(row: dict) -> list[str]:
    raw_ctx = row.get("contexts") or []
    if raw_ctx:
        return [str(c) for c in raw_ctx if str(c).strip()]
    gw = row.get("gateway_response") or {}
    if isinstance(gw, dict):
        sources = gw.get("sources") or []
        extracted: list[str] = []
        if isinstance(sources, list):
            for s in sources:
                if isinstance(s, dict):
                    for key in ("text", "content", "chunk", "snippet", "page_content"):
                        if s.get(key):
                            extracted.append(str(s[key]))
                            break
                elif isinstance(s, str) and s.strip():
                    extracted.append(s)
        if extracted:
            return extracted
        gw_ans = str(gw.get("answer") or "")
        if "Context:" in gw_ans:
            ctx_part = gw_ans.split("Context:", 1)[1]
            marker = "\n\nQuestion:"
            if marker in ctx_part:
                ctx_part = ctx_part.split(marker, 1)[0]
            if ctx_part.strip():
                return [ctx_part.strip()]
    return []


def _trim_contexts(contexts: list[str], max_contexts: int, max_context_chars: int) -> list[str]:
    trimmed: list[str] = []
    for c in contexts[:max_contexts]:
        s = str(c).strip()
        if max_context_chars > 0 and len(s) > max_context_chars:
            s = s[:max_context_chars] + "..."
        trimmed.append(s)
    return trimmed


def _metric_cache_key(
    config_name: str,
    row: dict,
    contexts: list[str],
    embed_model: str,
    metric_name: str,
    pass_tag: str = "",
) -> str:
    payload = {
        "config": config_name,
        "id": row.get("id"),
        "question": _cap_text(row.get("question", ""), 200),
        "answer": _cap_text(row.get("answer", ""), 320),
        "contexts": contexts,
        "reference_answer": _cap_text(row.get("reference_answer", ""), 320),
        "embed_model": embed_model,
        "metric": metric_name,
        "pass": pass_tag,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_metric_cache(cache_path: Path) -> dict[str, float]:
    cache: dict[str, float] = {}
    if not cache_path.exists():
        return cache
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = rec.get("cache_key")
        val = rec.get("value")
        if key and isinstance(val, (int, float)) and not math.isnan(float(val)):
            cache[str(key)] = float(val)
    return cache


def _append_metric_cache(cache_path: Path, key: str, value: float) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"cache_key": key, "value": value}, ensure_ascii=False) + "\n")


async def _call_single_metric_on_model(
    metric: object,
    call_kwargs: dict[str, object],
    max_retries: int,
    base_delay: float,
) -> float | None:
    attempt = 0
    while True:
        try:
            if hasattr(metric, "ascore"):
                sig = inspect.signature(metric.ascore)
                filtered = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
                res = await metric.ascore(**filtered)
            elif hasattr(metric, "score"):
                sig = inspect.signature(metric.score)
                filtered = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
                res = await asyncio.to_thread(metric.score, **filtered)
            else:
                raise RuntimeError(f"Metric {type(metric).__name__} has neither ascore nor score")
            return _extract_score(res)
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if _is_tpd_limit(msg) or _is_not_found(msg):
                raise
            rate_limited = _is_rate_limit(msg)
            is_transient = (
                rate_limited
                or "timeout" in low
                or "timed out" in low
                or "connection" in low
                or "502" in low
                or "503" in low
                or "504" in low
                or "failed to validate json" in low
                or "instructorretryexception" in low
                or "incompleteoutputexception" in low
            )
            if not is_transient or attempt >= max_retries:
                raise
            hint = _parse_retry_after_seconds(msg)
            if rate_limited:
                sleep_s = max(hint or 0.0, 18.0) + attempt * 4.0 + random.uniform(1.0, 2.5)
            else:
                sleep_s = max(hint or 0.0, base_delay + attempt * 4.0) + random.uniform(1.0, 2.5)
            print(
                f"  [retry {attempt + 1}/{max_retries}] sleeping {sleep_s:.1f}s ({type(exc).__name__})",
                flush=True,
            )
            await asyncio.sleep(sleep_s)
            attempt += 1


async def score_row_with_fallback(
    row: dict,
    metric_pools: list[tuple[str, dict[str, object]]],
    unavailable_models: set[str],
    metric_cache: dict[str, float],
    cache_file: Path,
    config_name: str,
    embed_model: str,
    max_retries: int,
    max_contexts: int,
    max_context_chars: int,
    pace_seconds: float,
    pass_tag: str = "",
) -> dict[str, float | None]:
    contexts = _trim_contexts(
        _extract_contexts(row),
        max_contexts=max_contexts,
        max_context_chars=max_context_chars,
    )
    question = _cap_text(str(row.get("question", "")), 200)
    answer = _cap_text(str(row.get("answer", "")), 320)
    reference = _cap_text(str(row.get("reference_answer", "") or row.get("ground_truth", "")), 320)

    call_kwargs = {
        "user_input": question,
        "question": question,
        "response": answer,
        "answer": answer,
        "retrieved_contexts": contexts,
        "contexts": contexts,
        "reference": reference,
        "ground_truth": reference,
    }

    print(f"[score] id={row.get('id')} pass={pass_tag or 'main'}", flush=True)
    scores: dict[str, float | None] = {}
    for idx, name in enumerate(METRIC_NAMES):
        m_key = _metric_cache_key(config_name, row, contexts, embed_model, name, pass_tag=pass_tag)
        if m_key in metric_cache:
            val = metric_cache[m_key]
            scores[name] = val
            print(f"  [cached] {name}={val}", flush=True)
            continue

        last_exc: Exception | None = None
        scored = False
        for m_id, m_map in metric_pools:
            if m_id in unavailable_models:
                continue
            try:
                val = await _call_single_metric_on_model(
                    m_map[name],
                    call_kwargs,
                    max_retries=max_retries,
                    base_delay=max(pace_seconds, 8.0),
                )
                scores[name] = val
                if isinstance(val, (int, float)) and not math.isnan(float(val)):
                    metric_cache[m_key] = float(val)
                    _append_metric_cache(cache_file, m_key, float(val))
                print(f"  [ok:{m_id}] {name}={val}", flush=True)
                scored = True
                break
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                if _is_tpd_limit(err_str):
                    unavailable_models.add(m_id)
                    print(f"  [tpd-exhausted:{m_id}] marked unavailable", flush=True)
                elif _is_not_found(err_str):
                    unavailable_models.add(m_id)
                    print(f"  [not-found:{m_id}] marked unavailable", flush=True)
                else:
                    print(f"  [err:{m_id}] {name}: {type(exc).__name__}", flush=True)

        if not scored:
            scores[name] = None
            if last_exc is not None:
                scores[f"{name}_error"] = str(last_exc)  # type: ignore[assignment]
            print(f"  [skip] {name}=None (no available model quota)", flush=True)

        if pace_seconds > 0 and idx < len(METRIC_NAMES) - 1:
            await asyncio.sleep(pace_seconds)

    return scores


async def run_scoring(args: argparse.Namespace) -> None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment.")

    client_kwargs: dict[str, object] = {"api_key": api_key, "max_retries": 0}
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    if base_url:
        client_kwargs["base_url"] = base_url

    raw_client = AsyncOpenAI(**client_kwargs)
    factory_params = inspect.signature(llm_factory).parameters
    factory_kwargs: dict[str, object] = {
        "provider": "openai",
        "client": raw_client,
    }
    if "mode" in factory_params:
        factory_kwargs["mode"] = instructor.Mode.MD_JSON
    if "max_tokens" in factory_params:
        factory_kwargs["max_tokens"] = args.max_tokens

    model_ids = [m.strip() for m in args.judge_models.split(",") if m.strip()]
    if not model_ids:
        raise RuntimeError("No judge models configured.")

    embeddings = FastEmbedRagasEmbeddings(model_name=args.embed_model)
    metric_pools: list[tuple[str, dict[str, object]]] = []
    for m_id in model_ids:
        j_llm = llm_factory(m_id, **factory_kwargs)
        if hasattr(j_llm, "max_tokens"):
            setattr(j_llm, "max_tokens", args.max_tokens)
        metric_pools.append((m_id, _build_metrics(j_llm, embeddings)))

    unavailable_models: set[str] = set()

    input_path = Path(args.input)
    rows = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.answerable_only:
        rows = [
            r
            for r in rows
            if not r.get("abstained")
            and str(r.get("category", "")).lower() not in {"unanswerable", "irrelevant"}
        ]
    if args.limit is not None:
        rows = rows[: args.limit]

    config_name = args.config or input_path.stem
    metric_cache = _load_metric_cache(Path(args.cache_file))
    sem = asyncio.Semaphore(args.concurrency)

    async def bounded_score(r: dict, p_tag: str = "") -> dict:
        async with sem:
            sc = await score_row_with_fallback(
                row=r,
                metric_pools=metric_pools,
                unavailable_models=unavailable_models,
                metric_cache=metric_cache,
                cache_file=Path(args.cache_file),
                config_name=config_name,
                embed_model=args.embed_model,
                max_retries=args.max_retries,
                max_contexts=args.max_contexts,
                max_context_chars=args.max_context_chars,
                pace_seconds=args.pace_seconds,
                pass_tag=p_tag,
            )
            out = dict(r)
            out["ragas"] = sc
            return out

    if args.noise_check:
        sample_rows = rows[: min(args.noise_sample_size, len(rows))]
        passes: list[list[dict]] = []
        for p_idx in range(1, args.noise_runs + 1):
            t0 = time.perf_counter()
            scored_pass = []
            for r in sample_rows:
                scored_pass.append(await bounded_score(r, f"run{p_idx}"))
            passes.append(scored_pass)
            print(
                f"[noise-check] pass {p_idx}/{args.noise_runs} completed in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

        noise_report: dict[str, dict[str, float | None]] = {}
        for m_name in METRIC_NAMES:
            per_row_stds: list[float] = []
            per_row_ranges: list[float] = []
            for r_idx in range(len(sample_rows)):
                vals = [
                    passes[p][r_idx]["ragas"].get(m_name)
                    for p in range(args.noise_runs)
                    if isinstance(passes[p][r_idx]["ragas"].get(m_name), (int, float))
                ]
                if len(vals) >= 2:
                    per_row_stds.append(statistics.stdev(vals))
                    per_row_ranges.append(max(vals) - min(vals))
            noise_report[m_name] = {
                "mean_row_stdev": round(statistics.mean(per_row_stds), 4) if per_row_stds else None,
                "max_row_range": round(max(per_row_ranges), 4) if per_row_ranges else None,
                "n_rows": len(per_row_stds),
            }

        noise_out = Path(args.noise_output)
        noise_out.parent.mkdir(parents=True, exist_ok=True)
        noise_out.write_text(json.dumps(noise_report, indent=2), encoding="utf-8")
        print(f"Wrote judge noise report -> {noise_out}", flush=True)
        print(json.dumps(noise_report, indent=2), flush=True)
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored_rows = []
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            rec = await bounded_score(r, "")
            scored_rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    summary: dict[str, float | None] = {}
    for m_name in METRIC_NAMES:
        vals = [
            r["ragas"].get(m_name)
            for r in scored_rows
            if isinstance(r.get("ragas", {}).get(m_name), (int, float))
        ]
        summary[m_name] = round(sum(vals) / len(vals), 4) if vals else None

    print(f"Scored {len(scored_rows)} rows -> {out_path}", flush=True)
    print("Mean Ragas summary:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score RAG eval JSONL outputs with Ragas + FastEmbed.")
    parser.add_argument("--input", default="eval/results/baseline.jsonl")
    parser.add_argument("--output", default="eval/results/baseline_ragas.jsonl")
    parser.add_argument("--config", default="")
    parser.add_argument(
        "--judge-models",
        default=os.getenv(
            "RAGAS_JUDGE_MODELS",
            "openai/gpt-oss-120b,openai/gpt-oss-20b,llama-3.3-70b-versatile",
        ),
    )
    parser.add_argument("--embed-model", default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--max-contexts", type=int, default=1)
    parser.add_argument("--max-context-chars", type=int, default=160)
    parser.add_argument("--pace-seconds", type=float, default=12.0)
    parser.add_argument("--cache-file", default="eval/results/ragas_cache.jsonl")
    parser.add_argument("--answerable-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--noise-check", action="store_true")
    parser.add_argument("--noise-runs", type=int, default=2)
    parser.add_argument("--noise-sample-size", type=int, default=2)
    parser.add_argument("--noise-output", default="docs/evidence/day5/ragas_noise_check.json")
    args = parser.parse_args()
    asyncio.run(run_scoring(args))


if __name__ == "__main__":
    main()
