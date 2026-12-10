#!/usr/bin/env bash
set -u
mkdir -p tests/reliability/logs
LOG="tests/reliability/logs/r27_03_invalid_document.log"
: > "$LOG"

{
  echo "=== R27.3: Invalid Document Rejection ==="
  echo "--- BEFORE ---"
  docker compose ps ingestion

  echo "--- DURING (posting invalid extension and fake non-PDF bytes) ---"
  docker compose run --rm --no-deps gateway python -c '
import urllib.error, urllib.request, uuid

def post_multipart(url, field, filename, content, mime):
    boundary = uuid.uuid4().hex
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n".encode(),
        content,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

for fname, data, mime in [
    ("notes.txt", b"not a pdf document", "text/plain"),
    ("corrupt.pdf", b"THIS_IS_NOT_A_VALID_PDF_HEADER", "application/pdf"),
]:
    st, txt = post_multipart("http://ingestion:8004/ingest", "file", fname, data, mime)
    print(f"FILE={fname} -> STATUS={st} BODY={txt}")
'

  echo "--- AFTER ---"
  docker compose ps ingestion
} 2>&1 | tee "$LOG"
