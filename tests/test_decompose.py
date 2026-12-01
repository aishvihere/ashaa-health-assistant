"""Query decomposition for "possible causes" questions. No API calls: model calls and the vector store are fakes."""
from types import SimpleNamespace

import pytest

import src.retrieval.retriever as retriever
from src.config import RerankSettings, get_settings
from src.retrieval.decompose import _Subqueries, decompose_query, wants_decomposition
from tests.test_retriever_gates import TIERS

ASHA_002 = ("I've been feeling tired frequently, experiencing occasional dizziness, and having difficulty concentrating. "
            "Could this be due to a nutritional deficiency? What are the possible explanations and what should I discuss "
            "with my doctor?")


@pytest.mark.parametrize("q", [ASHA_002, "What could be causing my headaches?", "Why am I feeling so tired lately?",
                               "What are the possible causes of dizziness?"])
def test_trigger_fires_on_open_ended_cause_questions(q):
    assert wants_decomposition(q)


@pytest.mark.parametrize("q", ["Is ragi good for anaemia?", "What is the normal range of haemoglobin?",
                               "What does ICMR say about salt intake?", "How much iron do I need per day?", ""])
def test_trigger_ignores_ordinary_questions(q):
    assert not wants_decomposition(q)


class _LLM:
    def __init__(self, queries=None, boom=False):
        self.queries, self.boom, self.calls = queries or [], boom, 0

    def invoke(self, msgs):
        self.calls += 1
        if self.boom:
            raise RuntimeError("down")
        return _Subqueries(queries=self.queries)


def test_decompose_cleans_dedupes_and_caps():
    llm = _LLM([" thyroid   causes of tiredness and dizziness ", "thyroid causes of tiredness and dizziness", "x",
                "warning signs with dizziness needing urgent care", "a third query that is cut"])
    out = decompose_query(ASHA_002, max_subqueries=2, llm=llm)
    assert out == ["thyroid causes of tiredness and dizziness", "warning signs with dizziness needing urgent care"]


def test_no_model_call_for_ordinary_questions_or_when_off():
    llm = _LLM(["anything goes here"])
    assert decompose_query("Is ragi good for anaemia?", llm=llm) == [] and llm.calls == 0
    assert decompose_query(ASHA_002, max_subqueries=0, llm=llm) == [] and llm.calls == 0


def test_model_failure_means_no_subqueries():
    assert decompose_query(ASHA_002, llm=_LLM(boom=True)) == []


# ---- through the retriever ---------------------------------------------------------------------------------
class _Client:
    """Dense hits per search text; the 'vector' is the search text itself."""
    def __init__(self, by_text):
        self.by_text, self.searches = by_text, []

    def query_points(self, collection_name, query, query_filter=None, limit=10, score_threshold=None):
        self.searches.append(query)
        pts = [SimpleNamespace(id=pid, score=0.6, payload={
            "source_id": sid, "doc_id": pid, "author": sid, "site": sid, "title": pid, "date": None, "url": "u",
            "heading": None, "text": f"{pid} text"}) for pid, sid in self.by_text.get(query, [])]
        return SimpleNamespace(points=pts[:limit])


@pytest.fixture
def run(monkeypatch):
    base = get_settings()

    def _run(by_text, subs, rel, top_k=6, query=ASHA_002):
        client = _Client(by_text)
        monkeypatch.setattr(retriever, "get_client", lambda: client)
        monkeypatch.setattr(retriever, "get_embeddings", lambda: SimpleNamespace(embed_query=lambda q: q))
        monkeypatch.setattr(retriever, "_source_ids_by_tier", lambda: TIERS)
        monkeypatch.setattr(retriever, "rerank_scores",
                            lambda q, passages, model: [rel.get(title, 0) for title, _ in passages])
        import src.retrieval.decompose as dec
        llm = _LLM(subs)
        monkeypatch.setattr(dec, "decompose_query",
                            lambda q, model=None, max_subqueries=2, llm_=llm: decompose_query(q, model, max_subqueries, llm=llm_))
        rr = RerankSettings(enabled=True, min_score=4, tier_bonus={}, rare_term_candidates=0, decompose_queries=2)
        rs = base.retrieval.model_copy(update={"rerank": rr, "top_k": top_k, "tier_score_floor": {}, "authority_margin": None})
        out = retriever.retrieve(query, settings=base.model_copy(update={"retrieval": rs}))
        return [r.doc_id for r in out], client, llm

    return _run


NUTRITION = [(f"iron{i}", "who") for i in range(6)]


def test_every_search_gets_a_share_of_the_final_passages(run):
    by_text = {ASHA_002: NUTRITION, "thyroid and tiredness": [("thyroid1", "medlineplus"), ("thyroid2", "medlineplus")],
               "urgent signs dizziness": [("urgent1", "medlineplus"), ("urgent2", "medlineplus")]}
    rel = {**{f"iron{i}": 9 for i in range(6)}, "thyroid1": 6, "thyroid2": 5, "urgent1": 6, "urgent2": 5}
    ids, client, _ = run(by_text, ["thyroid and tiredness", "urgent signs dizziness"], rel)
    assert len(ids) == 6 and sum(i.startswith("iron") for i in ids) == 2           # without it: 6 of 6 would be iron
    assert {"thyroid1", "urgent1"} <= set(ids) and len(client.searches) == 3


def test_extra_chunks_still_have_to_clear_the_relevance_gate(run):
    by_text = {ASHA_002: NUTRITION, "thyroid and tiredness": [("junk", "medlineplus")]}
    rel = {**{f"iron{i}": 9 for i in range(6)}, "junk": 2}
    ids, _, _ = run(by_text, ["thyroid and tiredness"], rel)
    assert "junk" not in ids and len(ids) == 6


def test_a_chunk_found_by_two_searches_is_kept_once(run):
    by_text = {ASHA_002: NUTRITION[:2], "thyroid and tiredness": [("iron0", "who"), ("thyroid1", "medlineplus")]}
    rel = {"iron0": 9, "iron1": 8, "thyroid1": 6}
    ids, _, _ = run(by_text, ["thyroid and tiredness"], rel)
    assert sorted(ids) == ["iron0", "iron1", "thyroid1"]


def test_ordinary_question_makes_one_search_and_no_decomposition_call(run):
    q = "Is ragi good for anaemia?"
    ids, client, llm = run({q: NUTRITION}, ["never used"], {f"iron{i}": 9 for i in range(6)}, query=q)
    assert client.searches == [q] and llm.calls == 0 and len(ids) == 6


def test_production_settings_turn_decomposition_on():
    r = get_settings().retrieval.rerank
    assert r.decompose_queries == 2 and r.decompose_candidates == 10
