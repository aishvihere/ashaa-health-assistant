'''Connecting the embeddings from generation.llm WITH metadata.py ,
Qdrant vector store client: create/open the collection, embed Records
from metadata.py, and upsert them with full citation metadata attached as
payload - so a search result comes back with everything needed to cite it,
no second lookup required.
'''



from __future__ import annotations

import os
import uuid
from dotenv import load_dotenv
from dataclasses import asdict
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, Filter, FieldCondition, MatchValue, PointStruct
)

from src.generation.llm import get_embeddings
from src.ingestion.metadata import Record

load_dotenv()

COLLECTION_NAME = "medical_knowledge_base"
EMBEDDING_DIM = 1536
BATCH_SIZE =  100

_NAMESPACE = uuid.UUID("c0ffee00-0000-0000-0000-000000000000")  # fixed, arbitrary

def get_client() -> QdrantClient:
    return QdrantClient(url=os.environ["QDRANT_URL"])


def ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

def _point_id(record: Record) -> str:
    """Deterministic, not random - built from what identifies this exact
    chunk. Re-running ingestion overwrites the same point instead of
    creating a duplicate, so ingestion is naturally idempotent."""
    key = f"{record.source_id}:{record.doc_id}:{record.chunk_index}"
    return str(uuid.uuid5(_NAMESPACE, key))

def upsert_records(records: list[Record], client: QdrantClient | None = None) -> int:
    client = client or get_client()
    ensure_collection(client)
    embeddings = get_embeddings()

    total = 0
    for i in range(0, len(records), BATCH_SIZE):
        batch = records[i:i + BATCH_SIZE]
        vectors = embeddings.embed_documents([r.text for r in batch])
        points = [
            PointStruct(id=_point_id(r), vector=v, payload=asdict(r))
            for r, v in zip(batch, vectors)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        total += len(points)
    return total


def delete_source(source_id: str, client: QdrantClient | None = None) -> None:
    """Remove all points for one source. Needed because upsert alone can't
    clean up: if chunking settings change later (re-tuning in Phase 7),
    re-running ingestion produces different chunk boundaries, and the old
    points from the previous boundaries would just sit there orphaned
    alongside the new ones unless explicitly cleared first."""
    client = client or get_client()
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(must=[FieldCondition(key="source_id", match=MatchValue(value=source_id))]),
    )

