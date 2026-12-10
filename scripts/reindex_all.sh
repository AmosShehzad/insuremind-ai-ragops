#!/usr/bin/env bash
set -euo pipefail

# Build the 5 required Qdrant collections for A18:
# Baseline: 512 tokens, 10% overlap (~51 tokens) -> policies_c512_o10
# C1: 256 tokens, 10% overlap (~26 tokens) -> policies_c256_o10
# C2: 1024 tokens, 10% overlap (~102 tokens) -> policies_c1024_o10
# O1: 512 tokens, 0% overlap (0 tokens) -> policies_c512_o0
# O2: 512 tokens, 20% overlap (~102 tokens) -> policies_c512_o20

CONFIGS=(
  "policies_c512_o10:512:51"
  "policies_c256_o10:256:26"
  "policies_c1024_o10:1024:102"
  "policies_c512_o0:512:0"
  "policies_c512_o20:512:102"
)

for entry in "${CONFIGS[@]}"; do
  IFS=":" read -r col chunk overlap <<< "$entry"
  echo "=== Indexing collection=${col} CHUNK_SIZE=${chunk} OVERLAP=${overlap} ==="
  COLLECTION="$col" QDRANT_COLLECTION="$col" CHUNK_SIZE="$chunk" OVERLAP="$overlap" \
    INGESTION_CHUNK_SIZE="$chunk" INGESTION_OVERLAP="$overlap" \
    python -m services.ingestion.reindex_cli 2>/dev/null || \
  COLLECTION="$col" QDRANT_COLLECTION="$col" CHUNK_SIZE="$chunk" OVERLAP="$overlap" \
    INGESTION_CHUNK_SIZE="$chunk" INGESTION_OVERLAP="$overlap" \
    python -c "
import asyncio, os
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from services.ingestion import main as ing_main, pipeline

col = os.environ['COLLECTION']
chunk_size = int(os.environ['CHUNK_SIZE'])
overlap = int(os.environ['OVERLAP'])
qdrant_url = os.getenv('QDRANT_URL', 'http://localhost:6333')
embed_url = os.getenv('EMBEDDING_URL', 'http://localhost:8001')
folder = Path(os.getenv('INGESTION_FOLDER', 'data/raw'))

tokenizer = ing_main.load_tokenizer()
client = QdrantClient(url=qdrant_url, timeout=60)
pipeline.configure_runtime(tokenizer, client)
if not client.collection_exists(col):
    client.create_collection(collection_name=col, vectors_config=VectorParams(size=384, distance=Distance.COSINE))

async def run_all():
    for pdf in sorted(folder.glob('*.pdf')):
        res = await pipeline.ingest_single_pdf(pdf, embed_url, qdrant_url, col, chunk_size, overlap, 'reindex_all')
        print(col, pdf.name, res.get('status'), res.get('chunks'))

asyncio.run(run_all())
client.close()
"
done
