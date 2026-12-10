#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOST_URL="${HOST_URL:-http://127.0.0.1:8081}"
RUN_TIME="${RUN_TIME:-2m}"
SPAWN_RATE="${SPAWN_RATE:-10}"
REPLICAS_LIST=(${REPLICAS:-1 2 4})
USERS_LIST=(${USERS:-1 10 25 50 100})

export MOCK_DELAY_MS="${MOCK_DELAY_MS:-800}"
export MOCK_ERROR_RATE="${MOCK_ERROR_RATE:-0}"

mkdir -p loadtest/results

wait_for_health() {
  local url="${1%/}/health"
  local attempts="${2:-60}"
  for _ in $(seq 1 "$attempts"); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "Health check failed for $url" >&2
  return 1
}

for R in "${REPLICAS_LIST[@]}"; do
  echo "=== Scaling services to R=${R} replicas ==="
  docker compose up -d --scale embedding="${R}" --scale retrieval="${R}" --scale generation="${R}" --scale gateway="${R}"
  wait_for_health "$HOST_URL" 60

  for U in "${USERS_LIST[@]}"; do
    prefix="loadtest/results/r${R}_u${U}"
    marker_file="${prefix}_window.txt"
    start_ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    start_epoch="$(date +%s)"

    echo "--- Running R=${R}, U=${U} (${RUN_TIME}) ---"
    locust -f loadtest/locustfile.py \
      --headless \
      -u "$U" \
      -r "$SPAWN_RATE" \
      --run-time "$RUN_TIME" \
      --host "$HOST_URL" \
      --csv "$prefix" \
      --only-summary || true

    end_ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    end_epoch="$(date +%s)"
    {
      echo "replicas=${R}"
      echo "users=${U}"
      echo "start_utc=${start_ts}"
      echo "end_utc=${end_ts}"
      echo "start_epoch=${start_epoch}"
      echo "end_epoch=${end_epoch}"
    } > "$marker_file"
  done
done
