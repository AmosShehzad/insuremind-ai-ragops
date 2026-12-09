from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request


URL = "http://localhost:8081/query"
COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 100
QUESTIONS = [
    "What is the maximum duration of a covered trip under the domestic air travel policy?",
    "What is the price of Bitcoin today?",
    "How do I bake chocolate cake?",
    "What dental costs are covered by the international travel wording?",
    "Does the policy cover a 90-minute flight delay?",
]


def main() -> int:
    latencies: list[float] = []
    errors = 0
    for index in range(COUNT):
        payload = json.dumps({
            "question": QUESTIONS[index % len(QUESTIONS)],
            "top_k": 5,
        }).encode("utf-8")
        request = urllib.request.Request(
            URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                response.read()
                if response.status >= 400:
                    errors += 1
        except Exception:
            errors += 1
        latencies.append((time.perf_counter() - started) * 1000)

    print(
        json.dumps(
            {
                "requests": COUNT,
                "errors": errors,
                "average_ms": round(statistics.fmean(latencies), 2),
                "p95_ms": round(
                    statistics.quantiles(latencies, n=20)[18]
                    if len(latencies) >= 20
                    else max(latencies, default=0),
                    2,
                ),
            },
            indent=2,
        )
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
