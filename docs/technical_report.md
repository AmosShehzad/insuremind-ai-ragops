# InsureMind AI RAGOps - Technical Report

## 1. Online Pipeline
- Entry traffic passes through nginx reverse proxy and gateway (:8000) defined in compose/app.yml.
- gateway enforces concurrency limits and bounded queue backpressure on /query, returning HTTP 429 with Retry-After and incrementing requests_rejected_total under overload.
- For admitted queries, gateway calls embedding (:8001) to vectorize the question, retrieval (:8002) to search Qdrant and evaluate abstention thresholds, and generation (:8003) backed by mock-llm (:8005) or configured LLM endpoints to synthesize grounded answers.
- Uncovered or low-confidence queries return abstained responses (abstained: true, INSUFFICIENT_CONTEXT) with empty citations.

## 2. Scaling and Bottlenecks
- Load test scripts and findings in loadtest/locustfile.py, scripts/run_loadtests.sh, docs/evidence/day6/a20_loadtest.md, and docs/evidence/day6/a21_bottleneck_tuning.md measure latency, throughput, and error rates across replica counts and user loads.
- compose/app.yml applies CPU limits and replica configurations tracked via scripts/collect_resources.py and docs/figures/resources_vs_replicas.svg.
- High-concurrency burst testing (A24.2, tests/reliability/logs/a24_02_high_concurrency.log) confirms fast HTTP 429 rejection instead of unbounded queue growth.

## 3. Ingestion Pipeline
- services/ingestion/main.py and services/ingestion/pipeline.py serve /ingest, /ingest/folder, and /documents (:8004), supporting worker partitioning (WORKER_INDEX, WORKER_COUNT) benchmarked in docs/figures/ingestion_throughput_vs_workers.svg.
- Invalid extensions (.txt) and non-%PDF byte headers are rejected with HTTP 400 (R27.3).
- Re-uploading an already indexed document returns status duplicate without duplicating vector chunks (R27.4).

## 4. Qdrant Design
- compose/infra.yml configures a 3-node Qdrant cluster (qdrant-1, qdrant-2, qdrant-3) with persistent storage and cluster replication.
- scripts/init_qdrant.py and scripts/reindex_all.sh manage collections and payload metadata (doc_id, doc_name, page, ingested_at).
- Service and node failure tests (R27.1-R27.2, docs/reliability_results.md) verify failure behavior and clean recovery on restart.

## 5. Evaluation
- Policy test sets in eval/dataset.jsonl are evaluated through scripts/run_eval.py, scripts/tune_tau.py, and scripts/score_ragas.py.
- Outputs in eval/results/ (baseline.csv, baseline.jsonl, baseline_ragas.jsonl, abstention.csv) and Day 5 evidence in docs/evidence/day5/ document retrieval quality, RAGAS scoring, and abstention threshold tuning.

## 6. Observability
- compose/app.yml provides prometheus (:9090), cadvisor (:8080), loki (:3100), alloy (:12345), and grafana (:3000).
- Services expose /metrics counters, gauges, and latency histograms alongside structured logs collected into Loki and inspected in docs/evidence/day4/.

## 7. Limitations
- Scanned or image-only PDFs without embedded text lack extractable text because no OCR stage is currently included.
- Live external LLM calls depend on provider rate limits and network reachability (docs/llm_rate_limits.md), making mock-llm essential for repeatable load runs.
- Local Docker Compose deployment on a single host does not cover automated cluster autoscaling or multi-host high availability.
