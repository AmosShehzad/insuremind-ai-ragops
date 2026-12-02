"""Initialize the policy collection and display Qdrant cluster information."""

from __future__ import annotations

import json
import os
import sys

import requests
from qdrant_client import QdrantClient, models


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "policies_c500_o50")
VECTOR_SIZE = 384
SHARD_NUMBER = 3
REPLICATION_FACTOR = 2


def _print_failure(error: Exception) -> None:
    response = getattr(error, "response", None)
    body = getattr(response, "text", None) if response is not None else None
    if not body:
        body = getattr(error, "content", None)
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="replace")
    if body:
        print(f"HTTP response body:\n{body}", file=sys.stderr)
    print(f"Error: {error}", file=sys.stderr)


def main() -> int:
    try:
        client = QdrantClient(url=QDRANT_URL)
        collections = client.get_collections().collections
        if any(collection.name == COLLECTION_NAME for collection in collections):
            print(
                f"Collection '{COLLECTION_NAME}' already exists; "
                "skipping creation."
            )
        else:
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
                shard_number=SHARD_NUMBER,
                replication_factor=REPLICATION_FACTOR,
            )
            print(f"Created collection '{COLLECTION_NAME}'.")

        cluster_response = requests.get(f"{QDRANT_URL}/cluster", timeout=10)
        cluster_response.raise_for_status()
        print("Cluster status:")
        print(json.dumps(cluster_response.json(), indent=2))

        info = client.get_collection(collection_name=COLLECTION_NAME)
        info_data = (
            info.model_dump(mode="json")
            if hasattr(info, "model_dump")
            else info.dict()
        )
        print("Collection info:")
        print(json.dumps(info_data, indent=2, default=str))
        params = info.config.params
        print(
            "Collection configuration: "
            f"shard_number={params.shard_number}, "
            f"replication_factor={params.replication_factor}"
        )
        if (
            params.shard_number != SHARD_NUMBER
            or params.replication_factor != REPLICATION_FACTOR
        ):
            print(
                "Warning: collection configuration differs from the requested "
                f"shard_number={SHARD_NUMBER}, "
                f"replication_factor={REPLICATION_FACTOR}.",
                file=sys.stderr,
            )
        return 0
    except Exception as error:
        _print_failure(error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
