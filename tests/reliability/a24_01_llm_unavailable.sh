#!/usr/bin/env bash
set -u
mkdir -p tests/reliability/logs
LOG="tests/reliability/logs/a24_01_llm_unavailable.log"
: > "$LOG"

{
  echo "=== A24.1: LLM API Unavailable (stop mock-llm) ==="
  echo "--- BEFORE ---"
  docker compose ps mock-llm generation-1 gateway-1

  echo "--- DURING (stopping mock-llm) ---"
  docker compose stop mock-llm
  docker compose run --rm --no-deps gateway python -c '
import json, urllib.error, urllib.request
req = urllib.request.Request(
    "http://gateway:8000/query",
    data=json.dumps({"question": "What is covered under health insurance?", "top_k": 3}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=20) as r:
        print("STATUS:", r.status, "BODY:", r.read().decode())
except urllib.error.HTTPError as e:
    print("HTTP_ERROR:", e.code, "BODY:", e.read().decode())
except Exception as e:
    print("EXC:", repr(e))
'

  echo "--- AFTER (restarting mock-llm & checking health) ---"
  docker compose start mock-llm
  sleep 3
  docker compose ps mock-llm gateway-1
  docker compose run --rm --no-deps gateway python -c '
import urllib.request
with urllib.request.urlopen("http://gateway:8000/health", timeout=10) as r:
    print("GATEWAY_HEALTH:", r.status, r.read().decode())
'
} 2>&1 | tee "$LOG"
