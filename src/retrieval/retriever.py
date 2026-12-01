"""Retrieval: embed a query, search Qdrant tier-by-tier - India-first
(tier 1), then WHO/CDC fallback (tier 2), then MedlinePlus last (tier 3) -
stopping once top_k results are filled.

This is a sequential cascade, not a blended ranking across tiers: a tier 1
match always outranks a tier 2 match even if the tier 2 match's similarity
score is marginally higher. That's deliberate - for India-focused clinical
guidance, source authority should win over a slightly better raw score from
a less-specific fallback source.

tier is looked up from sources.json at query time rather than stored in
Qdrant's payload: it's a source-level fact used only to decide search order,
not something any citation displays, so duplicating it into all 4,487+
points would mean a costly re-embed for a field nothing reads back.

Primary path (settings.retrieval.rerank.enabled): dense top-N across ALL tiers -> LLM reranker scores each
passage 0-10 -> passages below min_score dropped -> ranked by score plus a soft per-tier authority bonus ->
top_k. This replaced the strict cascade described below, which the retrieval lab showed costs ~0.16 nDCG
(weak first-tier chunks fill the slots). The cascade remains as the fallback if the reranker is off or its
call fails, so retrieval never depends on a second model being up.

Relevance gates (added after the ASHA-20 eval; see settings.yaml for the
measured numbers): "missing at this tier" used to mean only "no chunk scored
>= 0.4", so a tier whose weak off-topic chunks scored 0.42-0.44 (ICMR's one
Dietary Guidelines document, for a vitamin D or COVID query) still filled the
top slots ahead of an on-topic lower-tier chunk. Two optional gates:
  * tier_score_floor - an absolute minimum score per tier (ON for tier 1).
  * authority_margin - drop chunks scoring more than X below the best chunk
    overall (OFF: on labelled data the gap predicted relevance no better than
    chance, and would have dropped more relevant than irrelevant chunks).
Neither changes the cascade itself: a tier-1 chunk that clears its gate still
outranks a higher-scoring tier-2 chunk.

Dense-vector search only (query_points with a single embedding + metadata
filter) - no sparse/BM25 component yet. Qdrant supports true hybrid search
natively (sparse vectors + Prefetch/fusion), which was part of why Qdrant
was chosen over Chroma/pgvector in the first place - deliberately deferred
to retrieval tuning (Phase 7), not forgotten.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from qdrant_client.models import FieldCondition, Filter, MatchAny

from src.config import Settings, get_settings
from src.generation.llm import get_embeddings
from src.retrieval.reranker import rerank_scores
from src.vectorstore.qdrant_client import COLLECTION_NAME, get_client

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
SOURCES_PATH = ROOT / "config" / "sources.json"


@dataclass
class SearchResult:
    score: float
    source_id: str
    doc_id: str
    author: str | None
    site: str | None
    title: str | None
    date: str | None
    url: str
    heading: str | None
    text: str
    rerank_score: float | None = None   # 0-10 relevance from the LLM reranker; None when the cascade path was used


def _to_result(h) -> SearchResult:
    p = h.payload
    return SearchResult(score=h.score, source_id=p["source_id"], doc_id=p["doc_id"], author=p["author"], site=p["site"],
                        title=p["title"], date=p["date"], url=p["url"], heading=p["heading"], text=p["text"])


@lru_cache   # so that our source when called again, runs faster
def _source_ids_by_tier() -> dict[int, list[str]]:
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    by_tier: dict[int, list[str]] = {}
    for s in sources:
        by_tier.setdefault(s["tier"], []).append(s["id"])
    return by_tier


def _rare_term_candidates(client, qvec, query: str, exclude_ids: set, cfg) -> list[SearchResult]:
    """Extra reranker candidates: chunks containing the question's rare words (see src.retrieval.rare_terms). Never raises -
    if the word index or the vector fetch fails, retrieval simply proceeds with the dense candidates alone."""
    limit = getattr(cfg, "rare_term_candidates", 0)       # a settings object without the field means the feature is off
    if limit <= 0:
        return []
    try:
        from src.retrieval import rare_terms

        def fetch_vectors(ids):
            return {p.id: p.vector for p in client.retrieve(COLLECTION_NAME, ids=list(ids), with_payload=False, with_vectors=True)}

        found = rare_terms.supplement_candidates(rare_terms.get_index(client), query, qvec, fetch_vectors, exclude_ids,
                                                 limit=limit, max_df=getattr(cfg, "rare_term_max_df", 60))
    except Exception as exc:  # noqa: BLE001 - supplement is an improvement, never a dependency
        logger.warning("rare-term supplement skipped (%s)", type(exc).__name__)
        return []
    return [SearchResult(score=cos, source_id=p["source_id"], doc_id=p["doc_id"], author=p["author"], site=p["site"],
                         title=p["title"], date=p["date"], url=p["url"], heading=p["heading"], text=p["text"])
            for _, p, cos in found]


def _point_key(h):
    """Identity of a dense hit, for de-duplicating the same chunk found by several searches."""
    pid = getattr(h, "id", None)
    return pid if pid is not None else (h.payload["doc_id"], h.payload.get("heading"), h.payload["text"][:80])


def _diversify(ranked: list[tuple], top_k: int) -> list[tuple]:
    """ranked: (total, relevance, -dense_rank, result, group) best first. Takes the best remaining chunk of each group in
    turn until top_k, so every search (the question itself, then each decomposed one) is represented, then restores
    rank order. Groups with nothing left (or nothing above the gate) are skipped."""
    queues: dict[int, list[tuple]] = {}
    for r in ranked:
        queues.setdefault(r[4], []).append(r)
    picked: list[tuple] = []
    while len(picked) < top_k and any(queues.values()):
        for g in sorted(queues):
            if queues[g] and len(picked) < top_k:
                picked.append(queues[g].pop(0))
    picked.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    return picked


def _retrieve_reranked(client, qvec, query: str, top_k: int, score_threshold: float, settings: Settings) -> list[SearchResult]:
    """Dense top-N across ALL tiers -> LLM relevance scores -> drop below min_score -> rank by score + a soft
    authority bonus per tier -> top_k. May return fewer than top_k (or nothing): that is the abstention signal.

    For "possible causes" questions (settings.retrieval.rerank.decompose_queries > 0, see src.retrieval.decompose) a few
    extra searches widen the candidate pool; the reranker still scores everything against the user's own question."""
    cfg = settings.retrieval.rerank
    hits = client.query_points(collection_name=COLLECTION_NAME, query=qvec, limit=cfg.candidates,
                               score_threshold=score_threshold).points
    candidates = [_to_result(h) for h in hits]
    groups = [0] * len(candidates)
    extra = _rare_term_candidates(client, qvec, query, {getattr(h, "id", None) for h in hits}, cfg)
    candidates += extra
    groups += [0] * len(extra)

    n_sub = getattr(cfg, "decompose_queries", 0)
    subs = []
    if n_sub > 0:
        from src.retrieval.decompose import decompose_query

        subs = decompose_query(query, model=cfg.decompose_model or settings.llm.clinical_model, max_subqueries=n_sub)
    if subs:
        logger.info("decomposed into %s", subs)
        seen = {_point_key(h) for h in hits}
        for gi, sq in enumerate(subs, start=1):
            sub_hits = client.query_points(collection_name=COLLECTION_NAME, query=get_embeddings().embed_query(sq),
                                           limit=cfg.decompose_candidates, score_threshold=score_threshold).points
            for h in sub_hits:
                k = _point_key(h)
                if k not in seen:
                    seen.add(k)
                    candidates.append(_to_result(h))
                    groups.append(gi)
    if not candidates:
        return []
    rerank_query = query
    if subs:   # tell the reranker what else a complete answer needs, so cause/warning-sign passages are not scored as off-topic
        rerank_query = f"{query} (A complete answer should also cover: {'; '.join(subs)}.)"
    scores = rerank_scores(rerank_query, [(c.title, c.text[:cfg.passage_chars]) for c in candidates], model=cfg.model)
    tier_of = {sid: t for t, ids in _source_ids_by_tier().items() for sid in ids}
    ranked = []
    for i, (c, s) in enumerate(zip(candidates, scores)):
        if s < cfg.min_score:
            continue
        bonus = cfg.tier_bonus.get(tier_of.get(c.source_id), 0.0)
        ranked.append((s + bonus, s, -i, c, groups[i]))   # ties: higher relevance, then the better dense rank
    ranked.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    chosen = _diversify(ranked, top_k) if subs else ranked[:top_k]
    return [replace(r[3], rerank_score=r[1]) for r in chosen]


def retrieve(
    query: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
    settings: Settings | None = None,
    rerank: bool | None = None,
) -> list[SearchResult]:
    """`rerank`: True/False forces the reranker on/off for this call; None follows settings.retrieval.rerank.enabled."""
    settings = settings or get_settings()
    top_k = top_k if top_k is not None else settings.retrieval.top_k
    score_threshold = score_threshold if score_threshold is not None else settings.retrieval.score_threshold

    client = get_client()
    qvec = get_embeddings().embed_query(query)
    by_tier = _source_ids_by_tier()

    use_rerank = settings.retrieval.rerank.enabled if rerank is None else rerank
    if use_rerank:
        try:
            return _retrieve_reranked(client, qvec, query, top_k, score_threshold, settings)
        except Exception as exc:  # noqa: BLE001 - retrieval must still work if the reranker call fails
            logger.warning("reranker failed (%s); falling back to the tier cascade", type(exc).__name__)

    # Optional authority margin (settings.retrieval.authority_margin, OFF by
    # default): a chunk from any tier is dropped if it scores more than the
    # margin below the best chunk across ALL tiers.
    best_overall: float | None = None
    margin = settings.retrieval.authority_margin
    if margin is not None:
        top = client.query_points(
            collection_name=COLLECTION_NAME, query=qvec, limit=1, score_threshold=score_threshold,
        ).points
        if not top:
            return []
        best_overall = top[0].score

    results: list[SearchResult] = []
    for tier in settings.retrieval.tier_priority:
        remaining = top_k - len(results)
        if remaining <= 0:
            break
        source_ids = by_tier.get(tier, [])
        if not source_ids:
            continue

        # Per-tier relevance floor, applied on top of the global threshold, so
        # a tier's weak, off-topic matches don't count as "this tier has an
        # answer" and crowd out better material from lower tiers.
        floor = max(score_threshold, settings.retrieval.tier_score_floor.get(tier, 0.0))
        if best_overall is not None:
            floor = max(floor, best_overall - margin)

        hits = client.query_points(
            collection_name=COLLECTION_NAME,
            query=qvec,
            query_filter=Filter(must=[FieldCondition(key="source_id", match=MatchAny(any=source_ids))]),
            limit=remaining,
            score_threshold=floor,
        ).points

        results.extend(_to_result(h) for h in hits)
    return results
