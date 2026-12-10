#!/usr/bin/env sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p loadtest/results docs/evidence/day6

LLM_BASE_URL="${LLM_BASE_URL:-https://api.groq.com/openai/v1}"
export LLM_BASE_URL

if [ -z "${GROQ_API_KEY:-}" ]; then
  echo "GROQ_API_KEY must be set for the real-LLM run." >&2
  exit 2
fi
export GROQ_API_KEY

docker compose up -d --build --force-recreate --scale generation=2 generation

for users in 1 10; do
  locust \
    -f loadtest/locustfile.py \
    --host http://127.0.0.1:8081 \
    --headless \
    --users "$users" \
    --spawn-rate 10 \
    --run-time 180s \
    --csv "loadtest/results/real_llm_${users}_users" \
    --only-summary
done
