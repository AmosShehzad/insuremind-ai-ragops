from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task, tag

DATASET_PATH = Path(os.getenv("LOCUST_DATASET_PATH", "eval/dataset.jsonl"))

ANSWERABLE_CATEGORIES = {
    "simple_factual",
    "complex_conditional",
    "cross_document",
    "exclusions",
}
UNANSWERABLE_CATEGORIES = {"unanswerable"}
IRRELEVANT_CATEGORIES = {"irrelevant"}


def _load_dataset_buckets(path: Path) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "answerable": [],
        "unanswerable": [],
        "irrelevant": [],
        "all": [],
    }
    if not path.exists():
        return buckets

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        q = str(row.get("question", "")).strip()
        if not q:
            continue
        cat = str(row.get("category", "")).strip()
        item = {"id": row.get("id"), "category": cat, "question": q}
        buckets["all"].append(item)

        if cat in ANSWERABLE_CATEGORIES:
            buckets["answerable"].append(item)
        elif cat in UNANSWERABLE_CATEGORIES:
            buckets["unanswerable"].append(item)
        elif cat in IRRELEVANT_CATEGORIES:
            buckets["irrelevant"].append(item)

    return buckets


BUCKETS = _load_dataset_buckets(DATASET_PATH)


def _record_stage_latency(name: str, latency_ms: Any, ok: bool, exc: BaseException | None = None) -> None:
    if isinstance(latency_ms, (int, float)) and latency_ms >= 0:
        events.request.fire(
            request_type="STAGE",
            name=name,
            response_time=float(latency_ms),
            response_length=0,
            exception=None if ok else (exc or RuntimeError(f"Stage {name} failed")),
            context={},
        )


class RAGQueryUser(HttpUser):
    wait_time = between(1, 2)

    def _pick_question(self, bucket_name: str) -> dict[str, Any]:
        pool = BUCKETS.get(bucket_name) or BUCKETS["all"]
        if pool:
            return random.choice(pool)
        return {
            "id": 0,
            "category": bucket_name,
            "question": "What is covered under the travel insurance policy?",
        }

    def _send_query(self, bucket_name: str, request_label: str) -> None:
        item = self._pick_question(bucket_name)
        payload: dict[str, Any] = {"question": item["question"]}

        top_k_env = os.getenv("LOCUST_TOP_K")
        if top_k_env:
            payload["top_k"] = int(top_k_env)

        collection_env = os.getenv("LOCUST_COLLECTION")
        if collection_env:
            payload["collection"] = collection_env

        with self.client.post(
            "/query",
            json=payload,
            name=request_label,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
                return

            try:
                data = resp.json()
            except ValueError as exc:
                resp.failure(f"Invalid JSON response: {exc}")
                return

            timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
            emb_ms = timings.get("embedding_latency_ms", data.get("embedding_latency_ms"))
            ret_ms = timings.get("retrieval_latency_ms", data.get("retrieval_latency_ms"))
            gen_ms = timings.get("generation_latency_ms", data.get("generation_latency_ms"))

            _record_stage_latency("embedding", emb_ms, ok=True)
            _record_stage_latency("retrieval", ret_ms, ok=True)
            _record_stage_latency("generation", gen_ms, ok=True)
            resp.success()

    @task(8)
    @tag("query", "answerable", "embedding", "retrieval", "generation")
    def ask_answerable(self) -> None:
        self._send_query("answerable", "POST /query [answerable]")

    @task(1)
    @tag("query", "unanswerable", "embedding", "retrieval", "generation")
    def ask_unanswerable(self) -> None:
        self._send_query("unanswerable", "POST /query [unanswerable]")

    @task(1)
    @tag("query", "irrelevant", "embedding", "retrieval", "generation")
    def ask_irrelevant(self) -> None:
        self._send_query("irrelevant", "POST /query [irrelevant]")
