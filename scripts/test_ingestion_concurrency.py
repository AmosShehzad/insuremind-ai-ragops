import concurrent.futures
import os
import urllib.request
import uuid

INGESTION_URL = os.environ.get("INGESTION_URL", "http://localhost:8004/ingest")
SAMPLE_PDF = os.environ.get("SAMPLE_PDF", "/app/data/raw/Domestic-Air-Travel-Policy-Wording.pdf")


def send_upload(worker_id: int) -> tuple[int, str]:
    boundary = uuid.uuid4().hex
    with open(SAMPLE_PDF, "rb") as handle:
        content = handle.read()
    fname = os.path.basename(SAMPLE_PDF)
    body = (
        f"--{boundary}\r\n".encode()
        + f'Content-Disposition: form-data; name="file"; filename="{fname}"\r\n'.encode()
        + b"Content-Type: application/pdf\r\n\r\n"
        + content
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        INGESTION_URL,
        method="POST",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return worker_id, resp.read().decode()


def main() -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(send_upload, 1), pool.submit(send_upload, 2)]
        for fut in concurrent.futures.as_completed(futures):
            print(fut.result())


if __name__ == "__main__":
    main()
