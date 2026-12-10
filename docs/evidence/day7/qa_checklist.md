# Day 7 QA & Freeze Checklist

- [x] **Reliability Scenarios (A24 & R27)**: Completed — 7 failure scenarios tested with scripts in `tests/reliability/`, logs in `tests/reliability/logs/`, and summary in `docs/reliability_results.md`.
- [x] **Architecture Diagram (`docs/architecture.png`)**: Completed — diagram generated matching Compose services.
- [x] **README & Technical Report (A25, A26, R29, R30)**: Completed — `README.md` and `docs/technical_report.md` updated with pipeline, ports, curl examples, scaling/backpressure, ingestion, Qdrant, evaluation, observability, troubleshooting, and limitations.
- [ ] **R28 Fresh-Clone & Prune Test (`scripts/smoke.sh` & Clean Clone)**: **Not completed** — tested against the existing `insuremind-ai-ragops` Compose stack rather than a fresh clone after `docker system prune` with volumes removed, and `scripts/smoke.sh` is not present in `scripts/`.
- [ ] **PR Merge into `main` & Tag `v1.0-mandatory`**: **Not completed** until PR merges into `main` and `v1.0-mandatory` is pushed.
