# Day 4 LogQL Demonstration Queries

```logql
{compose_project=~".+"}
```

```logql
{compose_project=~".+"} |= "request_id"
```

```logql
{compose_project=~".+", service="gateway"} |= "completed gateway query orchestration"
```

```logql
{compose_project=~".+", service=~"generation|mock-llm"} |~ "503|504|timeout|failed|error"
```

```logql
{compose_project=~".+"} |~ "latency_ms|duration_ms" |~ "warning|error"
```
