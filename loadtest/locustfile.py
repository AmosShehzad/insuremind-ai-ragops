from __future__ import annotations

import json
from pathlib import Path
import random

from locust import HttpUser, between, tag, task


DATASET_PATH = Path(__file__).resolve().parents[1] / "eval" / "dataset.jsonl"


def load_questions() -> list[dict]:
    with DATASET_PATH.open(mode="r", encoding="utf-8") as dataset:
        return [json.loads(line) for line in dataset if line.strip()]


QUESTIONS = load_questions()


class InsureMindUser(HttpUser):
    wait_time = between(1, 2)

    @tag("query")
    @task(10)
    def answerable_query(self) -> None:
        row = random.choice(
            [
                item
                for item in QUESTIONS
                if item["category"] not in {"unanswerable", "irrelevant"}
            ]
        )
        self._query(row["question"], "answerable")

    @tag("unanswerable")
    @task(2)
    def unanswerable_query(self) -> None:
        row = random.choice(
            [
                item
                for item in QUESTIONS
                if item["category"] == "unanswerable"
            ]
        )
        self._query(row["question"], "unanswerable")

    @tag("irrelevant")
    @task(2)
    def irrelevant_query(self) -> None:
        row = random.choice(
            [
                item
                for item in QUESTIONS
                if item["category"] == "irrelevant"
            ]
        )
        self._query(row["question"], "irrelevant")

    def _query(self, question: str, workload: str) -> None:
        with self.client.post(
            "/query",
            json={"question": question, "top_k": 5},
            name=f"/query [{workload}]",
            catch_response=True,
        ) as response:
            if response.status_code >= 400:
                response.failure(
                    f"status={response.status_code}: {response.text[:200]}"
                )
            else:
                try:
                    payload = response.json()
                    if "answer" not in payload:
                        response.failure("response missing answer")
                    else:
                        response.success()
                except ValueError:
                    response.failure("response is not valid JSON")
