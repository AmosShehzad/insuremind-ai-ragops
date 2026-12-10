# Day 7 QA & Freeze Checklist

- [x] **Reliability Scenarios (A24 & R27)**: 7 scenarios executed with scripts in `tests/reliability/`, logs in `tests/reliability/logs/`, and summary in `docs/reliability_results.md`.
- [x] **Architecture Diagram (`docs/architecture.png`)**: Exported and aligned with `compose/app.yml` and `compose/infra.yml`.
- [x] **README & Technical Report**: Updated `README.md` and drafted `docs/technical_report.md`.
- [ ] **Dedicated `scripts/smoke.sh` & Isolated Fresh-Clone Run**: Not completed (`scripts/smoke.sh` is not present in `scripts/`, and verification ran against the existing workspace/Compose stack rather than a brand-new clone).
- [ ] **Merge to `main` & Push Tag `v1.0-mandatory`**: Not completed yet (next step).
