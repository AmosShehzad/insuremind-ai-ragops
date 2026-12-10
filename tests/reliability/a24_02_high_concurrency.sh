#!/usr/bin/env bash
set -u
mkdir -p tests/reliability/logs
LOG="tests/reliability/logs/a24_02_high_concurrency.log"
: > "$LOG"

{
  echo "=== A24.2: High Concurrent Load Backpressure (100 burst requests) ==="
  echo "--- BEFORE ---"
  docker compose run --rm --no-deps gateway python -c '
import urllib.request
with urllib.request.urlopen("http://gateway:8000/metrics", timeout=10) as r:
    lines = [l for l in r.read().decode().splitlines() if "requests_rejected_total" in l and not l.startswith("#")]
    print("REJECTED_BEFORE:", lines)
'

  echo "--- DURING (100 concurrent /query requests) ---"
  docker compose run --rm --no-deps gateway python -c '
import asyncio, json, time, urllib.error, urllib.request
URL = "http://gateway:8000/query"
PAYLOAD = json.dumps({"question": "What is covered under health insurance?", "top_k": 3}).encode()

async def one():
    t0 = time.perf_counter()
    def _call():
        req = urllib.request.Request(URL, data=PAYLOAD, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, None, (time.perf_counter() - t0) * 1000
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Retry-After"), (time.perf_counter() - t0) * 1000
        except Exception as e:
            return "EXC", repr(e), (time.perf_counter() - t0) * 1000
    return await asyncio.to_thread(_call)

async def main():
    res = await asyncio.gather(*(one() for _ in range(100)))
    counts = {}
    retry_afters = set()
    ms_429 = []
    for code, ra, ms in res:
        counts[code] = counts.get(code, 0) + 1
        if code == 429:
            retry_afters.add(ra)
            ms_429.append(ms)
    print("STATUS_COUNTS:", counts)
    print("RETRY_AFTER_HEADERS:", sorted(x for x in retry_afters if x is not None))
    if ms_429:
        print(f"429_MS_AVG: {sum(ms_429)/len(ms_429):.1f}, 429_MS_MAX: {max(ms_429):.1f}")

asyncio.run(main())
'

  echo "--- AFTER ---"
  docker compose run --rm --no-deps gateway python -c '
import urllib.request
with urllib.request.urlopen("http://gateway:8000/metrics", timeout=10) as r:
    lines = [l for l in r.read().decode().splitlines() if "requests_rejected_total" in l and not l.startswith("#")]
    print("REJECTED_AFTER:", lines)
'
} 2>&1 | tee "$LOG"
