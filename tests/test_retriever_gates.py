"""Unit tests for the retrieval relevance gates (tier_score_floor, authority_margin).
No API calls: a fake Qdrant client returns scripted (source, score) hits and the
embedding call is stubbed."""
from types import SimpleNamespace

import pytest

import src.retrieval.retriever as retriever
from src.config import RerankSettings, get_settings

TIERS = {1: ["icmr"], 2: ["who", "journal_articles"], 3: ["medlineplus"]}


class FakeClient:
    def __init__(self, hits):  # hits: list of (source_id, score)
        self.hits = hits

    def query_points(self, collection_name, query, query_filter=None, limit=10, score_threshold=None):
        allowed = None
        if query_filter is not None:
            allowed = set(query_filter.must[0].match.any)
        found = [h for h in self.hits if (allowed is None or h[0] in allowed) and (score_threshold is None or h[1] >= score_threshold)]
        found.sort(key=lambda h: -h[1])
        points = [SimpleNamespace(score=s, payload={
            "source_id": sid, "doc_id": f"{sid}-doc", "author": sid, "site": sid, "title": f"{sid} title",
            "date": None, "url": "u", "heading": None, "text": f"{sid} {s}"}) for sid, s in found[:limit]]
        return SimpleNamespace(points=points)


@pytest.fixture
def run(monkeypatch):
    base = get_settings()

    def _run(hits, floor=None, margin=None, top_k=6):
        monkeypatch.setattr(retriever, "get_client", lambda: FakeClient(hits))
        monkeypatch.setattr(retriever, "get_embeddings", lambda: SimpleNamespace(embed_query=lambda q: [0.0]))
        monkeypatch.setattr(retriever, "_source_ids_by_tier", lambda: TIERS)
        rs = base.retrieval.model_copy(update={"tier_score_floor": floor or {}, "authority_margin": margin, "top_k": top_k,
                                                "rerank": RerankSettings(enabled=False)})   # these tests cover the cascade path
        return [(r.source_id, round(r.score, 2)) for r in retriever.retrieve("q", settings=base.model_copy(update={"retrieval": rs}))]

    return _run


def test_no_gates_weak_tier1_still_crowds_out_a_strong_tier2_chunk(run):
    hits = [("icmr", 0.43), ("icmr", 0.42), ("journal_articles", 0.61), ("medlineplus", 0.50)]
    assert [s for s, _ in run(hits, top_k=2)] == ["icmr", "icmr"]  # the bug being fixed


def test_tier_floor_lets_the_on_topic_lower_tier_chunk_through(run):
    hits = [("icmr", 0.43), ("icmr", 0.42), ("journal_articles", 0.61), ("medlineplus", 0.50)]
    assert [s for s, _ in run(hits, floor={1: 0.45}, top_k=2)] == ["journal_articles", "medlineplus"]


def test_tier1_chunk_that_clears_its_floor_still_outranks_a_higher_scoring_tier2_chunk(run):
    hits = [("icmr", 0.47), ("who", 0.62)]
    assert run(hits, floor={1: 0.45}) == [("icmr", 0.47), ("who", 0.62)]  # authority still wins


def test_floor_never_lowers_the_global_threshold(run):
    hits = [("icmr", 0.41), ("who", 0.39)]
    assert run(hits, floor={1: 0.30}) == [("icmr", 0.41)]  # 0.30 < score_threshold 0.4, so 0.4 applies


def test_floor_only_applies_to_the_listed_tier(run):
    hits = [("who", 0.42), ("medlineplus", 0.41)]
    assert run(hits, floor={1: 0.45}) == [("who", 0.42), ("medlineplus", 0.41)]


def test_margin_off_by_default(run):
    hits = [("icmr", 0.44), ("who", 0.70)]
    assert run(hits) == [("icmr", 0.44), ("who", 0.7)]


def test_margin_drops_chunks_far_below_the_best_overall_when_enabled(run):
    hits = [("icmr", 0.44), ("who", 0.70), ("medlineplus", 0.62)]
    assert run(hits, margin=0.10) == [("who", 0.7), ("medlineplus", 0.62)]


def test_margin_keeps_a_tier1_chunk_within_the_margin_and_ranks_it_first(run):
    hits = [("icmr", 0.62), ("who", 0.70)]
    assert run(hits, margin=0.10) == [("icmr", 0.62), ("who", 0.7)]


def test_margin_with_no_hits_at_all_returns_empty(run):
    assert run([("icmr", 0.2)], margin=0.10) == []


def test_real_settings_have_tier1_floor_on_and_margin_off():
    r = get_settings().retrieval
    assert r.tier_score_floor.get(1) == 0.45
    assert r.authority_margin is None
