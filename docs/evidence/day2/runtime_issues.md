# Day 2 Runtime Issues and Fixes

## Ingestion timeouts observed

On 2026-12-05, the first ingestion attempt for the 24-chunk travel policy began embedding at 19:46:41 UTC and failed at 19:47:41 with `embedding service timeout`. The ingestion client makes two attempts with a 30-second timeout each. The embedding service later logged those requests, which shared the same request ID, at 234.4 seconds and 221.3 seconds. This indicates the timed-out server-side work continued while the client retried, duplicating expensive inference.

Later embedding attempts for the same document completed in about 20.4 seconds and 19.4 seconds. The logs support a slow first-inference/warm-up path; they do not prove which internal FastEmbed operation caused the delay.

## Qdrant upsert timeout observed

A later attempt completed embedding in about 20.4 seconds but timed out during Qdrant upsert. Qdrant reported that one of three shards failed, a peer had no target shard, and peer connections were unavailable. The next upsert completed in about 2.1 seconds. This was a separate cluster-readiness issue, not the cause of the initial embedding timeout.

## Changes made

- The embedding service now runs a small inference during its FastAPI lifespan before it becomes healthy and logs the warm-up duration as `model_warmup_completed`.
- The embedding healthcheck has a five-minute startup period to allow the observed cold-start delay.
- Ingestion now waits for the embedding service and all three Qdrant nodes to become healthy. Qdrant peers 2 and 3 wait for peer 1 to become healthy before starting.
- Added a regression test confirming model inference runs during startup.

`HTTP_TIMEOUT_SECONDS` is not read by ingestion; ingestion's embedding calls use a 30-second timeout in `pipeline.py`. Increasing that unrelated setting would not fix the observed first-inference delay.

## Validation status

- Compose configuration validation passed.
- All eight embedding tests passed using a local `fastembed` stub. The normal local pytest run could not collect because `fastembed` is not installed in the host Python environment, so real model inference was not tested locally.
- Day 2 end-to-end verification is being rerun after rebuilding the updated service images. Its results will be recorded after V1-V10 complete.
