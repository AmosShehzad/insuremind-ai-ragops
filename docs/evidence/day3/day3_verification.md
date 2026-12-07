# Day 3 Verification Evidence (2026-12-07)

- **R9:** 3-node Qdrant cluster (`qdrant-1`, `qdrant-2`, `qdrant-3`), collection `policies_c512_o10` (`green`, 3 shards, replication factor 2, 2 active replicas per shard), 63 points indexed from `Domestic-Air-Travel-Policy-Wording.pdf` (24 chunks) and `Policy-Wording-ScheduleEx.-Countries.pdf` (39 chunks). Scanned PDFs (`Home-Insurance-Policy-Wording.pdf`, `Motor-Insurance-Policy-Wording.pdf`) had 0 extractable text.
- **R10:** `Points Count` remained `63` across `docker compose down` and `docker compose up -d` (without `-v`).
- **R11:** `ingestion-1` and `ingestion-2` healthy; parallel duplicate uploads returned `status: duplicate` and kept `Points Count` at `63`.
- **R12:** Structured single-line JSON logs verified across services (`timestamp`, `service`, `level`, `request_id`, `event`, `duration_ms`).
- **R13:** `check_dataset.py` verified 25 questions (`simple_factual: 5`, `cross_document: 10`, `exclusions: 5`, `unanswerable: 5`); remaining categories (`complex_conditional: 10`, `irrelevant: 5`, `simple_factual: +10`) assigned to Amos for the 50-question Day 5 target.
- **A9:** Bitcoin and spacecraft queries returned `abstained: true` (`INSUFFICIENT_CONTEXT`, empty citations); domestic air travel query returned `abstained: false` with citations.
- **A10:** Stopping `mock-llm` on a non-abstaining query triggered `max_retries: 2` and returned `503 Service Unavailable` in `6854 ms` (`< 10s`) with no stack trace.
- **A11:** Replicas healthy and load-balanced across `:8081`.
- **Day 3 Section D Chaos:** Stopping `compose-embedding-2` during 25 queries and stopping `qdrant-3` during 20 queries both completed with zero query failures and recovered cleanly.
