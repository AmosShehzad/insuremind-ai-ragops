# Groq Rate Limits, Retry/Backoff, and Graceful Fallback (R25)

## 1. Run Summary & Observed Metrics (`real_llm_u1_3m` & `real_llm_u10_3m`)

Both 3-minute runs targeted `http://127.0.0.1:8081` using `loadtest/locustfile.py` with `GROQ_API_KEY` unset and no active listener on port `8081`, so requests failed immediately with connection-level errors (`HTTP 0:`) before reaching Groq:

| Run | Duration | Users | Requests | Throughput | HTTP 429 Errors | Other Errors (`HTTP 0:`) | Avg Latency | P95 Latency | Observed TPM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `real_llm_u1_3m` | `3m` (`180s`) | `1` | `51` | `0.29 req/s` | `0` | `51` (`100.0%`) | `2036.2 ms` | `2061.0 ms` | `0 TPM` (no 200 responses) |
| `real_llm_u10_3m` | `3m` (`180s`) | `10` | `504` | `2.82 req/s` | `0` | `504` (`100.0%`) | `2033.8 ms` | `2100.0 ms` | `0 TPM` (no 200 responses) |

### Provider Rate-Limit Mechanics (Groq)
- **Limit buckets:** Groq enforces organization- and model-level limits across **RPM** (requests per minute), **RPD** (requests per day), **TPM** (tokens per minute), and **TPD** (tokens per day) (with separate input/output TPM where configured; cached tokens do not count toward rate limits).
- **Response headers:** Groq returns `x-ratelimit-limit-requests`, `x-ratelimit-remaining-requests`, `x-ratelimit-reset-requests`, `x-ratelimit-limit-tokens`, `x-ratelimit-remaining-tokens`, and `x-ratelimit-reset-tokens` on responses, and adds `retry-after` (in seconds) when returning HTTP `429 Too Many Requests`.

## 2. Retry & Backoff Policy
- **Honor `retry-after`:** On HTTP `429` responses, parse the `retry-after` header and wait at least the specified duration before retrying.
- **Exponential backoff + jitter:** When `retry-after` is absent or on transient network/5xx errors, apply exponential backoff with small random jitter so parallel workers do not synchronize retries.
- **Cap retry attempts & budget:** Limit retries per request (`max_retries`) and respect request timeout budgets so slow/throttled retries do not exhaust worker threads or queue backlog.

## 3. Graceful Fallback
- **Degraded response on exhaustion/outage:** When retries are exhausted or `GROQ_API_KEY` / upstream LLM connectivity is unavailable (`HTTP 0` / `429` / `5xx`), return a structured fallback message grounded in retrieved policy passages (or an explicit service-unavailable notice) rather than crashing the gateway.
- **Token & concurrency control:** Keep `max_tokens` bounded to expected answer length and pace concurrent LLM calls to stay below per-model RPM/TPM ceilings.
