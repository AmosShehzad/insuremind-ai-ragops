from __future__ import annotations

import json
import os
import sys
from typing import Any
import urllib.error
import urllib.request


def get_json(url: str, timeout: float = 5.0) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
    collection = os.getenv("QDRANT_COLLECTION", "policies_c512_o10")

    try:
        cluster_data = get_json(f"{qdrant_url}/cluster")
        col_data = get_json(f"{qdrant_url}/collections/{collection}")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"ERROR querying Qdrant at {qdrant_url}: {exc}", file=sys.stderr)
        return 1

    cluster_res = cluster_data.get("result") or {}
    peers = cluster_res.get("peers") or {}
    raft_info = cluster_res.get("raft_info") or {}

    print("=== QDRANT CLUSTER PEERS ===")
    print(f"Status : {cluster_res.get('status')}")
    print(f"Leader : {raft_info.get('leader')} | Role: {raft_info.get('role')} | Term: {raft_info.get('term')}")
    for peer_id, info in peers.items():
        print(f"  - peer_id={peer_id} uri={info.get('uri')}")

    col_res = col_data.get("result") or {}
    params = (col_res.get("config") or {}).get("params") or {}
    print(f"\n=== COLLECTION: {collection} ===")
    print(f"Status             : {col_res.get('status')}")
    print(f"Points Count       : {col_res.get('points_count')}")
    print(f"Shard Number       : {params.get('shard_number')}")
    print(f"Replication Factor : {params.get('replication_factor')}")

    try:
        info_data = get_json(f"{qdrant_url}/collections/{collection}/cluster")
        info_res = info_data.get("result") or {}
        local_peer = info_res.get("peer_id")
        print("\n=== SHARDS & REPLICA LOCATIONS ===")
        by_shard: dict[int, list[tuple[Any, str, str]]] = {}
        for s in info_res.get("local_shards") or []:
            sid = s.get("shard_id")
            by_shard.setdefault(sid, []).append((local_peer, str(s.get("state")), "local"))
        for s in info_res.get("remote_shards") or []:
            sid = s.get("shard_id")
            by_shard.setdefault(sid, []).append((s.get("peer_id"), str(s.get("state")), "remote"))
        for sid in sorted(by_shard.keys(), key=lambda x: (x is None, x)):
            reps = by_shard[sid]
            print(f"  Shard {sid} (replicas={len(reps)}):")
            for pid, state, loc in reps:
                print(f"    - peer_id={pid} state={state} ({loc})")
    except Exception as exc:
        print(f"\n(Shard replica detail endpoint note: {exc})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())