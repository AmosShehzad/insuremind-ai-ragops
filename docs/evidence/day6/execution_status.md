# Day 6 Execution Status

## Implemented

- Locust workload using the 50-row evaluation dataset
- 3 x 5 replica/user matrix runner
- Mock-LLM delay and error environment configuration
- Prometheus/cAdvisor resource collection
- Locust and resource graph generation
- CPU limits of 1.0 CPU for gateway, embedding, retrieval, and generation
- Real-Groq 1-user and 10-user run script
- Ingestion 1-worker and 2-worker benchmark script
- Matrix and CSV sanity checker
- Bounded 429 retries in the generation service

## Static Validation

- Python files compile successfully.
- Docker Compose configuration validates successfully.
- Locust discovers `InsureMindUser`.
- Docker images and core containers start successfully.

## Runtime Blocker

The full 15-cell mock matrix could not complete in the current workspace because
existing Qdrant 2 and Qdrant 3 volumes retain stale Raft consensus state.
Both replicas exit with status 101 and cannot recover from the known peers.
No volume removal or destructive reset was performed.

The mock-LLM, embedding, generation, retrieval, and Prometheus containers
were individually brought up, but gateway smoke tests timed out during the
embedding or retrieval stages. This environment state must be cleared by an
approved Qdrant volume reset or recovery step before the matrix can produce
real benchmark data.

## Remaining Execution

After Qdrant is recovered:

1. Run `scripts/run_loadtests.sh`.
2. Run `python scripts/make_graphs.py`.
3. Run `python scripts/check_loadtest_results.py`.
4. Run the 100-user bottleneck re-test and record before/after evidence.
5. Run `scripts/run_real_llm.sh` with `GROQ_API_KEY` set.
6. Run the 1-worker and 2-worker ingestion benchmark.
