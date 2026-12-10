#!/usr/bin/env bash
set -u
mkdir -p tests/reliability/logs
LOG="tests/reliability/logs/r27_01_embedding_replica_failure.log"
: > "$LOG"

{
  echo "=== R27.1: Embedding Replica Failure ==="
  echo "--- BEFORE ---"
  docker compose ps embedding-1 embedding-2

  echo "--- DURING (stopping embedding-2) ---"
  docker compose stop embedding-2
  docker compose ps embedding-1 embedding-2
  docker compose run --rm --no-deps gateway python -c '
import json, urllib.error, urllib.request
req = urllib.request.Request(
    "http://gateway:8000/query",
    data=json.dumps({"question": "What is covered under motor insurance?", "top_k": 3}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=20) as r:
        body = json.loads(r.read().decode())
        print("QUERY_STATUS:", r.status, "ABSTAINED:", body.get("abstained"), "ANSWER_LEN:", len(body.get("answer") or ""))
except urllib.error.HTTPError as e:
    print("QUERY_HTTP_ERROR:", e.code, e.read().decode())
'

  echo "--- AFTER (restarting embedding-2) ---"
  docker compose start embedding-2
  sleep 3
  docker compose ps embedding-1 embedding-2
} 2>&1 | tee "$LOG"
