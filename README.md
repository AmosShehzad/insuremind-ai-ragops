# InsureMind AI

A scalable RAGOps-based insurance policy intelligence system.

## Project Overview

InsureMind AI uses Retrieval-Augmented Generation (RAG) to answer questions from insurance policy documents with source citations.

## API Documentation

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Does the travel insurance policy cover medical emergencies abroad?", "top_k": 5}'
```

The gateway accepts the legacy `query` field as an alias for `question` for backward compatibility. New clients should use `question` per blueprint Â§2.3.

## Team

- Amos Shehzad — Dev A
- Muhammad Rizwan — Dev B

## Development Status

Day 4 ï¿½ Observability implementation, with metrics, Grafana, Loki/Alloy, alerts, and a 50-question evaluation dataset.

## Evaluation Dataset

The evaluation dataset uses JSONL: each non-empty line is one JSON object. The row schema contains:

- `id`: unique row identifier
- `category`: one of `simple_factual`, `complex_conditional`, `cross_document`, `exclusions`, `unanswerable`, or `irrelevant`
- `question`: question text
- `reference_answer`: free-text reference answer
- `source_doc`: policy PDF filename
- `source_page`: positive PDF page number; use a list matching `source_doc` for cross-document rows
- `verified_by`: reviewer name
- `verified_at`: verification date in `YYYY-MM-DD` format

Category ownership:

- Rizwan: 5 `simple_factual`, 10 `cross_document`, 5 `exclusions`, and 5 `unanswerable` questions
- Amos: 10 `simple_factual`, 10 `complex_conditional`, and 5 `irrelevant` questions

For `cross_document` entries, `source_doc` and `source_page` are parallel lists, for example `["policy_a.pdf", "policy_b.pdf"]` and `[4, 12]`. For `unanswerable` entries, use `source_doc: "none"`, `source_page: 0`, and the required `ABSTAIN - this information is not present in the provided policy documents.` reference answer.

Amos can use `eval/dataset.amos_template.jsonl` as the schema reference and save completed rows to `eval/dataset.amos.jsonl`.

Validate Rizwan's dataset with:

```sh
python scripts/check_dataset.py
```

On Day 5, generate the combined dataset with:

```sh
cat eval/dataset.jsonl eval/dataset.amos.jsonl > eval/dataset_full.jsonl
```
