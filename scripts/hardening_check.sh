#!/usr/bin/env bash
set -euo pipefail

GATEWAY_URL="${GATEWAY_URL:-http://localhost:8081}"

echo "1. Checking cluster status..."
python ./scripts/cluster_status.py

echo "2. Checking abstention on out-of-context queries..."
for q in "What does the policy say about Bitcoin?" "Does this cover spacecraft launches?"; do
  resp=$(curl -sS -X POST "${GATEWAY_URL}/query" -H "Content-Type: application/json" -d "{\"query\":\"${q}\"}")
  echo "$q -> $resp"
  echo "$resp" | grep -q '"abstained":true'
done

echo "3. Checking grounded answer on in-context query..."
ans=$(curl -sS -X POST "${GATEWAY_URL}/query" -H "Content-Type: application/json" -d '{"query":"What is covered under domestic air travel insurance?"}')
echo "$ans" | grep -q '"abstained":false'
echo "Hardening check passed."
