"""Retrieval variants compared by the lab. Each returns a ranked list of candidate dicts:
{key, source_id, tier, title, heading, text, score}.

  baseline        production retrieve(): tier cascade, tier-1 floor 0.45, top 6
  dense           dense only, ALL tiers pooled, top 6 (isolates the effect of the tier cascade)
  bm25            sparse BM25 only (diagnostic)
  hybrid          dense + BM25 fused with reciprocal-rank fusion, top 6
  rerank_dense    dense top 20 -> LLM relevance scores -> top 6
  rerank_hybrid   hybrid top 20 -> LLM relevance scores -> top 6
  rerank_tiered   hybrid top 20 -> LLM scores -> keep relevant (>= TAU), order by tier then score, top 6
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pydantic import BaseModel  # noqa: E402
from qdrant_client.models import FusionQuery, Fusion, Prefetch, SparseVector  # noqa: E402

from bm25 import query_vector  # noqa: E402
from build_hybrid import HYBRID  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.generation.llm import get_chat_llm  # noqa: E402
from src.retrieval.retriever import _source_ids_by_tier, retrieve  # noqa: E402
from src.vectorstore.qdrant_client import get_client  # noqa: E402

TOP_K = 6
CANDIDATES = 20
TAU = 6  # LLM relevance score (0-10) at or above which a chunk counts as relevant for the tiered variant
_TIER = {s: t for t, ids in _source_ids_by_tier().items() for s in ids}


def _key(source_id: str, doc_id: str, text: str) -> str:
    return hashlib.sha1(f"{source_id}|{doc_id}|{text[:240]}".encode("utf-8")).hexdigest()[:16]


def _cand(payload: dict, score: float) -> dict:
    return {"key": _key(payload["source_id"], payload["doc_id"], payload["text"]), "source_id": payload["source_id"],
            "tier": _TIER.get(payload["source_id"]), "title": payload.get("title"), "heading": payload.get("heading"),
            "text": payload["text"], "score": float(score)}


def baseline(query: str) -> list[dict]:
    # rerank=False: the lab's baseline is the OLD tier cascade, even though production now reranks by default
    return [_cand({"source_id": r.source_id, "doc_id": r.doc_id, "text": r.text, "title": r.title, "heading": r.heading}, r.score)
            for r in retrieve(query, rerank=False)]


def dense(qvec: list[float], n: int) -> list[dict]:
    pts = get_client().query_points(HYBRID, query=qvec, using="dense", limit=n, with_payload=True).points
    return [_cand(p.payload, p.score) for p in pts]


def bm25(query: str, n: int) -> list[dict]:
    idx, val = query_vector(query)
    if not idx:
        return []
    pts = get_client().query_points(HYBRID, query=SparseVector(indices=idx, values=val), using="bm25", limit=n, with_payload=True).points
    return [_cand(p.payload, p.score) for p in pts]


def hybrid(qvec: list[float], query: str, n: int, prefetch: int = 50) -> list[dict]:
    idx, val = query_vector(query)
    pre = [Prefetch(query=qvec, using="dense", limit=prefetch)]
    if idx:
        pre.append(Prefetch(query=SparseVector(indices=idx, values=val), using="bm25", limit=prefetch))
    pts = get_client().query_points(HYBRID, prefetch=pre, query=FusionQuery(fusion=Fusion.RRF), limit=n, with_payload=True).points
    return [_cand(p.payload, p.score) for p in pts]


# ---------------------------------------------------------------------------- LLM reranker
class _Item(BaseModel):
    id: int
    score: int


class _Scores(BaseModel):
    scores: list[_Item]


RERANK_PROMPT = (
    "You rate how useful each numbered passage is for answering the user's medical question. "
    "Score 0-10: 9-10 = states the information needed to answer; 6-8 = clearly relevant and helpful but partial; "
    "3-5 = same general topic but does not help answer this question; 0-2 = unrelated. Be strict: shared keywords "
    "or the same disease name is NOT enough - the passage must contain something that helps answer THIS question. "
    "Judge only the passage text. Return a score for every passage id."
)


def _rerank_llm():
    # gpt-6-luna only accepts the default temperature, so build the client directly instead of via get_chat_llm (which pins 0.0)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=get_settings().llm.chat_model).with_structured_output(_Scores)


def rerank_scores(query: str, cands: list[dict]) -> list[float]:
    """One call, all candidates; returns a 0-10 relevance score per candidate (same order)."""
    block = "\n\n".join(f"[{i}] ({c['title']}) {c['text'][:650]}" for i, c in enumerate(cands, start=1))
    msgs = [("system", RERANK_PROMPT), ("human", f"Question: {query}\n\nPassages:\n{block}")]
    for attempt in range(3):
        try:
            out = _rerank_llm().invoke(msgs)
            by_id = {it.id: it.score for it in out.scores}
            return [float(by_id.get(i, 0)) for i in range(1, len(cands) + 1)]
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                raise
            if "temperature" in str(exc).lower():
                pass
    return [0.0] * len(cands)


def rerank(query: str, cands: list[dict], k: int = TOP_K) -> tuple[list[dict], list[float]]:
    scores = rerank_scores(query, cands)
    order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))  # stable: ties keep retrieval order
    return [{**cands[i], "rerank": scores[i]} for i in order[:k]], scores


def rerank_tiered(cands: list[dict], scores: list[float], k: int = TOP_K, tau: float = TAU) -> list[dict]:
    keep = [{**c, "rerank": s} for c, s in zip(cands, scores) if s >= tau]
    keep.sort(key=lambda c: (c["tier"], -c["rerank"]))
    return keep[:k]


def run_all(query: str, qvec: list[float]) -> dict:
    """Runs every variant for one query. `_timing` holds seconds per variant stage (rerank stages include the
    retrieval they depend on; `baseline` includes its own query embedding, the others receive a precomputed one)."""
    import time

    out: dict = {}
    timing: dict[str, float] = {}

    def timed(name, fn):
        t = time.perf_counter()
        r = fn()
        timing[name] = round(time.perf_counter() - t, 3)
        return r

    out["baseline"] = timed("baseline", lambda: baseline(query))
    dense20 = timed("dense", lambda: dense(qvec, CANDIDATES))
    out["dense"] = dense20[:TOP_K]
    out["bm25"] = timed("bm25", lambda: bm25(query, TOP_K))
    hyb20 = timed("hybrid", lambda: hybrid(qvec, query, CANDIDATES))
    out["hybrid"] = hyb20[:TOP_K]
    t = time.perf_counter()
    out["rerank_dense"], _ = rerank(query, dense20)
    timing["rerank_dense"] = round(timing["dense"] + time.perf_counter() - t, 3)
    t = time.perf_counter()
    out["rerank_hybrid"], hs = rerank(query, hyb20)
    timing["rerank_hybrid"] = round(timing["hybrid"] + time.perf_counter() - t, 3)
    out["rerank_tiered"] = rerank_tiered(hyb20, hs)
    timing["rerank_tiered"] = timing["rerank_hybrid"]
    out["_dense10"] = dense20[:10]
    out["_hybrid10"] = hyb20[:10]
    out["_timing"] = timing
    return out
