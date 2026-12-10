#!/usr/bin/env bash
set -u
mkdir -p tests/reliability/logs
LOG="tests/reliability/logs/r27_04_duplicate_document.log"
: > "$LOG"

{
  echo "=== R27.4: Duplicate Document Handling ==="
  SAMPLE_PDF="data/raw/Motor-Insurance-Policy-Wording.pdf"
  echo "--- BEFORE ---"
  ls -lh "$SAMPLE_PDF"

  echo "--- DURING (ingesting same PDF twice) ---"
  docker compose run --rm --no-deps -v "$(pwd)/$SAMPLE_PDF:/tmp/sample.pdf:ro" gateway python -c '
import urllib.error, urllib.request, uuid

def post_pdf(url, path, fname):
    boundary = uuid.uuid4().hex
    with open(path, "rb") as f:
        content = f.read()
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{fname}\"\r\nContent-Type: application/pdf\r\n\r\n".encode(),
        content,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

for run_idx in (1, 2):
    st, txt = post_pdf("http://ingestion:8004/ingest", "/tmp/sample.pdf", "Motor-Insurance-Policy-Wording.pdf")
    print(f"RUN={run_idx} -> STATUS={st} BODY={txt}")
'

  echo "--- AFTER ---"
  docker compose ps ingestion
} 2>&1 | tee "$LOG"
