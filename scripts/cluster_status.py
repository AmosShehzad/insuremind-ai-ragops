"""Print Qdrant peer, shard distribution, and health information."""

from __future__ import annotations

import json
import os
import sys
from urllib.parse import quote

import requests


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "policies_c500_o50")


def _raise_for_response(response: requests.Response) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError:
        print(f"HTTP response body:\n{response.text}", file=sys.stderr)
        raise


def main() -> int:
    try:
        cluster_response = requests.get(f"{QDRANT_URL}/cluster", timeout=10)
        _raise_for_response(cluster_response)
        cluster_payload = cluster_response.json()
        cluster = cluster_payload.get("result", {})
        peers = cluster.get("peers", {})
        peer_items = peers.items() if isinstance(peers, dict) else enumerate(peers)

        peer_details: list[tuple[str, str]] = []
        for peer_id, peer in peer_items:
            uri = peer.get("uri", "unknown") if isinstance(peer, dict) else str(peer)
            peer_details.append((str(peer_id), uri))

        print(f"Peer count: {len(peer_details)}")
        print("Peer URIs:")
        for peer_id, uri in peer_details:
            print(f"  {peer_id}: {uri}")

        collection_url = (
            f"{QDRANT_URL}/collections/{quote(COLLECTION_NAME, safe='')}/cluster"
        )
        shard_response = requests.get(collection_url, timeout=10)
        _raise_for_response(shard_response)
        shard_info = shard_response.json().get("result", {})
        distribution = {
            "local_shards": shard_info.get("local_shards", []),
            "remote_shards": shard_info.get("remote_shards", []),
            "shard_transfers": shard_info.get("shard_transfers", []),
        }
        print("Shard distribution:")
        print(json.dumps(distribution, indent=2))

        health_response = requests.get(f"{QDRANT_URL}/readyz", timeout=10)
        _raise_for_response(health_response)
        health = health_response.text.strip() or "ready"
        print(f"Health: HTTP {health_response.status_code} ({health})")
        print(f"Cluster status: {cluster_payload.get('status', 'unknown')}")
        return 0
    except Exception as error:
        if not isinstance(error, requests.HTTPError):
            response = getattr(error, "response", None)
            body = getattr(response, "text", None) if response is not None else None
            if body:
                print(f"HTTP response body:\n{body}", file=sys.stderr)
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
