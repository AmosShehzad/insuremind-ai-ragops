#!/usr/bin/env sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

REPLICAS="${REPLICAS:-1 2 4}"
USERS="${USERS:-1 10 25 50 100}"
DURATION="${DURATION:-120s}"
SPAWN_RATE="${SPAWN_RATE:-10}"

mkdir -p loadtest/results docs/evidence/day6

for r in $REPLICAS; do
  export MOCK_DELAY_MS="${MOCK_DELAY_MS:-800}"
  export MOCK_ERROR_RATE="${MOCK_ERROR_RATE:-0}"

  docker compose up -d --build \
    --scale embedding="$r" \
    --scale retrieval="$r" \
    --scale generation="$r" \
    --scale gateway="$r"

  docker compose up -d mock-llm

  for attempt in $(seq 1 60); do
    if docker compose ps --format json | grep -q '"Health":"healthy"' 2>/dev/null; then
      break
    fi
    sleep 2
  done

  docker compose ps

  for u in $USERS; do
    prefix="r${r}_u${u}"
    started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '%s\n' "$started" > "loadtest/results/${prefix}_start.txt"

    locust \
      -f loadtest/locustfile.py \
      --host http://127.0.0.1:8081 \
      --headless \
      --users "$u" \
      --spawn-rate "$SPAWN_RATE" \
      --run-time "$DURATION" \
      --csv "loadtest/results/${prefix}" \
      --only-summary

    ended="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '%s\n' "$ended" > "loadtest/results/${prefix}_end.txt"

    python scripts/collect_resources.py \
      --replicas "$r" \
      --users "$u" \
      --started "$started" \
      --ended "$ended"
  done
done
