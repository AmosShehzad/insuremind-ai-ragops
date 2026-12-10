#!/usr/bin/env bash
set -u
mkdir -p tests/reliability/logs
LOG="tests/reliability/logs/a24_03_uncovered_abstention.log"
: > "$LOG"

{
  echo "=== A24.3: Uncovered-Topic Query Abstention ==="
  echo "--- BEFORE ---"
  docker compose run --rm --no-deps gateway python -c '
import urllib.request
with urllib.request.urlopen("http://gateway:8000/health", timeout=10) as r:
    print("HEALTH:", r.status, r.read().decode())
'

  echo "--- DURING (querying uncovered topic) ---"
  docker compose run --rm --no-deps gateway python -c '
import json, urllib.request
req = urllib.request.Request(
    "http://gateway:8000/query",
    data=json.dumps({
        "question": "What is the warp drive plasma containment deductible under Mars colony life policies?",
        "top_k": 3,
    }).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=20) as r:
    data = json.loads(r.read().decode())
    print("STATUS:", r.status)
    print("ABSTAINED:", data.get("abstained"))
    print("ANSWER:", data.get("answer"))
    print("CITATIONS_COUNT:", len(data.get("citations") or []))
'

  echo "--- AFTER ---"
  docker compose ps gateway-1 gateway-2
} 2>&1 | tee "$LOG"
