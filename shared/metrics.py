from prometheus_client import Counter, Gauge, Histogram


http_requests_total = Counter(
    "http_requests_total",
    "HTTP requests handled by a service.",
    ("service", "method", "endpoint", "status"),
)
http_request_duration_seconds = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ("service", "method", "endpoint"),
)
stage_latency_seconds = Histogram(
    "stage_latency_seconds",
    "Latency of a RAG pipeline stage.",
    ("stage",),
)
llm_tokens_total = Counter(
    "llm_tokens_total",
    "LLM tokens consumed.",
    ("type",),
)
llm_cost_usd_total = Counter(
    "llm_cost_usd_total",
    "Estimated LLM cost in USD.",
)
errors_total = Counter(
    "errors_total",
    "Application errors.",
    ("service", "stage", "error"),
)

