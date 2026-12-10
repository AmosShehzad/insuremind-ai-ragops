# InsureMind AI RAGOps

Production-oriented Retrieval-Augmented Generation (RAG) and RAGOps pipeline for insurance policy documents, deployed with Docker Compose and instrumented with Prometheus, Grafana, Loki, Alloy, and cAdvisor.

![System Architecture](docs/architecture.png)

## Architecture & Compose Layout

- **compose/infra.yml**: 3-node Qdrant vector cluster (qdrant-1, qdrant-2, qdrant-3) with persistent storage and cluster replication.
- **compose/app.yml**: Edge reverse proxy (nginx:alpine), API gateway (gateway), embedding service (embedding), retrieval service (retrieval), generation service (generation), ingestion service (ingestion), mock LLM backend (mock-llm), and observability services (prometheus, grafana, loki, alloy, cadvisor).

## Deployment & Ports

Start infrastructure and application services from the repository root:

  docker compose -f compose/infra.yml up -d
  docker compose -f compose/app.yml up -d

| Component / Service | Compose File | Port(s) | Role |
| :--- | :--- | :--- | :--- |
| gateway | compose/app.yml | 8000 | Entry API (/query, /health, /metrics) and backpressure (429) |
| embedding | compose/app.yml | 8001 | Query and document chunk embedding service |
| retrieval | compose/app.yml | 8002 | Qdrant vector search and abstention filtering |
| generation | compose/app.yml | 8003 | Grounded answer synthesis using retrieved chunks |
| ingestion | compose/app.yml | 8004 | PDF validation, chunking, deduplication, and folder ingestion |
| mock-llm | compose/app.yml | 8005 | Local/simulated LLM endpoint for load and reliability tests |
| qdrant-1..qdrant-3 | compose/infra.yml | 6333-6335 (qdrant-1), 6333-6334 (qdrant-2, qdrant-3) | Distributed vector database nodes |
| prometheus | compose/app.yml | 9090 | Metrics scraping and time-series storage |
| cadvisor | compose/app.yml | 8080 | Container CPU and memory telemetry |
| loki / alloy | compose/app.yml | 3100 / 12345 | Log collection and querying |
| grafana | compose/app.yml | 3000 | Dashboards and operational visualization |

## API & curl Examples

Query an insurance policy question:

  curl -s -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"question": "What is covered under home insurance?", "top_k": 3}'

Ingest a PDF policy document:

  curl -s -X POST http://localhost:8004/ingest -F "file=@data/raw/Home-Insurance-Policy-Wording.pdf"

Check health, indexed documents, and Prometheus metrics:

  curl -s http://localhost:8000/health
  curl -s http://localhost:8004/documents
  curl -s http://localhost:8000/metrics | grep requests_rejected_total

## Scaling & Backpressure (A23)

- Horizontal & CPU Scaling: Services scale across replicas in compose/app.yml with explicit CPU limits so replicas add real compute capacity.
- Gateway Backpressure: gateway enforces a concurrency semaphore and bounded wait queue on /query, returning HTTP 429 with Retry-After: 1 and incrementing requests_rejected_total (queue_full and queue_timeout) when overloaded.

## Troubleshooting

- LLM Upstream Timeouts (503 / upstream_timeout): Verify mock-llm is running (docker compose ps mock-llm) or external LLM settings are valid; see docs/llm_rate_limits.md.
- Embedding Timeouts (504 / upstream_timeout): Verify embedding containers are healthy (docker compose ps embedding).
- Qdrant Cluster or Collection Issues: Check qdrant-1, qdrant-2, and qdrant-3 via docker compose -f compose/infra.yml ps and initialize collections using scripts/init_qdrant.py or scripts/reindex_all.sh.
- PDF Ingestion Errors (400 / invalid_extension or invalid_pdf): Upload a valid .pdf file starting with %PDF and containing extractable text.

## Dataset & Evaluation

- Source Policies (data/raw/): Domestic-Air-Travel-Policy-Wording.pdf, Home-Insurance-Policy-Wording.pdf, Motor-Insurance-Policy-Wording.pdf, and Policy-Wording-ScheduleEx.-Countries.pdf.
- Evaluation Suite (eval/ & scripts/): Uses eval/dataset.jsonl with scripts/run_eval.py, scripts/tune_tau.py, and scripts/score_ragas.py, saving outputs in eval/results/ and threshold analysis in docs/evidence/day5/.

## Experiment & Reliability Results

- Reliability Suite (A24 & R27): All 7 failure scenarios have scripts in tests/reliability/, logs in tests/reliability/logs/, and a summary table in docs/reliability_results.md.
- Load, Ingestion & Rate-Limit Evidence: See docs/evidence/day6/a20_loadtest.md, docs/evidence/day6/a21_bottleneck_tuning.md, docs/llm_rate_limits.md, and charts in docs/figures/.
