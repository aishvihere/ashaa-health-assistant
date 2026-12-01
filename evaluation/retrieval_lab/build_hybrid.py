"""Copy the production collection into a SEPARATE hybrid collection
(dense + BM25 sparse vectors). The production collection is only read.

    python evaluation/retrieval_lab/build_hybrid.py

Idempotent: re-running recreates the experiment collection from scratch.
No embedding calls - the dense vectors are copied as they are.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from qdrant_client.models import Distance, Modifier, PointStruct, SparseVector, SparseVectorParams, VectorParams  # noqa: E402

from bm25 import doc_vector, tokenize  # noqa: E402
from src.vectorstore.qdrant_client import COLLECTION_NAME, get_client  # noqa: E402

HYBRID = "medical_knowledge_base_hybrid_lab"


def main() -> None:
    c = get_client()
    points, off = [], None
    while True:
        batch, off = c.scroll(COLLECTION_NAME, limit=500, offset=off, with_payload=True, with_vectors=True)
        points += batch
        if off is None:
            break
    print(f"read {len(points)} points from {COLLECTION_NAME}")
    dim = len(points[0].vector)

    def bm25_text(p):  # title + heading help exact-term matches on names like "Thyroid Tests"
        pl = p.payload
        return f"{pl.get('title') or ''} {pl.get('heading') or ''} {pl['text']}"

    toks = [tokenize(bm25_text(p)) for p in points]
    avg = sum(len(t) for t in toks) / len(toks)
    print(f"average document length: {avg:.1f} tokens")

    if c.collection_exists(HYBRID):
        c.delete_collection(HYBRID)
    c.create_collection(
        HYBRID,
        vectors_config={"dense": VectorParams(size=dim, distance=Distance.COSINE)},
        sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
    )
    for i in range(0, len(points), 200):
        batch = []
        for p, t in zip(points[i:i + 200], toks[i:i + 200]):
            idx, val = doc_vector(t, avg)
            batch.append(PointStruct(id=p.id, vector={"dense": p.vector, "bm25": SparseVector(indices=idx, values=val)}, payload=p.payload))
        c.upsert(HYBRID, points=batch)
    print(f"wrote {c.count(HYBRID).count} points to {HYBRID}")


if __name__ == "__main__":
    main()
