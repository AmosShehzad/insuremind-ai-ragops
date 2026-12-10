#!/usr/bin/env bash
set -u
mkdir -p tests/reliability/logs
LOG="tests/reliability/logs/r27_02_qdrant_node_failure.log"
: > "$LOG"

{
  echo "=== R27.2: Qdrant Node Failure ==="
  echo "--- BEFORE ---"
  docker compose ps qdrant-1 qdrant-2 qdrant-3

  echo "--- DURING (stopping qdrant-3) ---"
  docker compose stop qdrant-3
  docker compose ps qdrant-1 qdrant-2 qdrant-3
  docker compose run --rm --no-deps gateway python -c '
import json, urllib.error, urllib.request
req = urllib.request.Request(
    "http://gateway:8000/query",
    data=json.dumps({"question": "What is covered under home insurance?", "top_k": 3}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=20) as r:
        body = json.loads(r.read().decode())
        print("QUERY_STATUS:", r.status, "ABSTAINED:", body.get("abstained"), "CITATIONS:", len(body.get("citations") or []))
except urllib.error.HTTPError as e:
    print("QUERY_HTTP_ERROR:", e.code, e.read().decode())
'

  echo "--- AFTER (restarting qdrant-3) ---"
  docker compose start qdrant-3
  sleep 3
  docker compose ps qdrant-1 qdrant-2 qdrant-3
} 2>&1 | tee "$LOG"
