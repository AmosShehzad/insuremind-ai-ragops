# Reliability Results (Day 7 — A24 & R27)

## Summary Table

| ID | Scenario | Script | Log | Observed Result | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| A24.1 | LLM API unavailable (`mock-llm` stopped) | `tests/reliability/a24_01_llm_unavailable.sh` | `tests/reliability/logs/a24_01_llm_unavailable.log` | `/query` returned HTTP `503` (`upstream_timeout`, `stage: "generation"`); recovered after `mock-llm` restart (`gateway` `/health` `200`). | Pass |
| A24.2 | High concurrent load (100 burst requests) | `tests/reliability/a24_02_high_concurrency.sh` | `tests/reliability/logs/a24_02_high_concurrency.log` | `92` HTTP `429` (`Retry-After: 1`) and `8` HTTP `200`; `requests_rejected_total` incremented (`queue_full` and `queue_timeout`). | Pass |
| A24.3 | Uncovered-topic query abstention | `tests/reliability/a24_03_uncovered_abstention.sh` | `tests/reliability/logs/a24_03_uncovered_abstention.log` | Out-of-domain query returned HTTP `200`, `abstained: true`, `answer: "INSUFFICIENT_CONTEXT"`, and `0` citations. | Pass |
| R27.1 | Embedding service failure (`embedding` stopped) | `tests/reliability/r27_01_embedding_replica_failure.sh` | `tests/reliability/logs/r27_01_embedding_replica_failure.log` | `/query` returned HTTP `504` (`upstream_timeout`, `stage: "embedding"`) while stopped; recovered after restart. | Pass |
| R27.2 | Qdrant node failure (`qdrant-3` stopped) | `tests/reliability/r27_02_qdrant_node_failure.sh` | `tests/reliability/logs/r27_02_qdrant_node_failure.log` | `/query` remained reachable (`HTTP 200`) during node stop; `qdrant-3` restarted cleanly. | Pass |
| R27.3 | Invalid document rejection | `tests/reliability/r27_03_invalid_document.sh` | `tests/reliability/logs/r27_03_invalid_document.log` | Non-PDF extension and non-`%PDF` payload rejected with HTTP `400`. | Pass |
| R27.4 | Duplicate document handling | `tests/reliability/r27_04_duplicate_document.sh` | `tests/reliability/logs/r27_04_duplicate_document.log` | First upload indexes document; second identical upload returns `status: "duplicate"` without re-indexing chunks. | Pass |

## Before / During / After Notes

- **A24.1 (LLM API Unavailable):** Verified `mock-llm`, `generation`, and `gateway` healthy before stopping `mock-llm`; observed structured `503` error during outage; restarted `mock-llm` and verified `/health` `200` after.
- **A24.2 (High Concurrent Load):** Recorded `requests_rejected_total` before 100-request burst, observed fast `429` throttling with `Retry-After: 1`, and confirmed counter increment after.
- **A24.3 (Uncovered-Topic Abstention):** Verified `/health` `200` before, observed `abstained: true` and `INSUFFICIENT_CONTEXT` with zero citations on an out-of-domain query, and confirmed `gateway` healthy after.
- **R27.1–R27.4 (Ingestion & Infrastructure Resilience):** Exercised `embedding`, `qdrant-3`, and `ingestion` (`POST /ingest`) across stop/start recovery, malformed uploads, and duplicate uploads, leaving services running after each test.
