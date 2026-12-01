"""Rare-term support: retrieval supplement + output-guard term coverage. All in-memory: no Qdrant, no model calls.

Background (2026-11-24): "Is ragi good for anaemia?" cited a WHO page that never mentions ragi, because the ragi chunks ranked
28th by dense score (outside the reranker's 20 candidates) and nothing checked that the answer's subject appeared in its
sources. See src/retrieval/rare_terms.py.
"""
import pytest

from src.agents import output_guard as og
from src.agents.output_guard import NOT_IN_SOURCES_TEMPLATE, output_guard
from src.retrieval import rare_terms as rt
from src.retrieval.retriever import SearchResult, _rare_term_candidates
from src.config import RerankSettings


def _chunk(text, title="Doc", source="who"):
    return {"source_id": source, "doc_id": title, "author": "A", "site": "S", "title": title, "date": "2025",
            "url": "https://example.org/" + title, "heading": None, "text": text}


def _corpus():
    """70 generic anaemia/iron chunks (so those words are COMMON), one ragi chunk, one diabetes chunk."""
    items = [(f"p{i}", _chunk("Anaemia means low haemoglobin. Iron deficiency is the commonest cause of anaemia.", "WHO Anaemia"))
             for i in range(70)]
    items.append(("ragi1", _chunk("Ragi (finger millet) is rich in iron and calcium and is a staple in many Indian diets.", "Dietary Guidelines", "icmr")))
    items.append(("dm1", _chunk("Diabetes mellitus requires monitoring of blood glucose.", "Diabetes guideline", "icmr")))
    return rt.RareTermIndex.from_chunks(items)


@pytest.fixture
def index():
    return _corpus()


def test_spelling_variants_and_plurals_fold_together():
    assert rt.tokens("Nachni and finger millet") == ["ragi", "ragi"]
    assert rt.tokens("Anemia, anaemia, hemoglobins") == ["anaemia", "anaemia", "haemoglobin"]
    assert rt.tokens("lentils") == ["lentil"]


def test_hindi_script_yields_no_checkable_words():
    assert rt.tokens("रागी एनीमिया में फ़ायदेमंद है?") == []


def test_common_words_are_not_specific_but_rare_ones_are(index):
    assert rt.specific_terms("Is ragi good for anaemia?", index, max_df=60) == ["ragi"]


def test_filler_and_the_assistants_name_are_not_subjects(index):
    assert rt.specific_terms("Hello ASHAA, please recommend something for breakfast", index, max_df=60) == []


def test_unseen_word_is_specific_but_a_typo_of_a_known_word_is_not(index):
    assert rt.specific_terms("Is quinoa good for anaemia?", index, max_df=60) == ["quinoa"]
    assert rt.specific_terms("what is diabtes", index, max_df=60) == []


def test_hinglish_question_does_not_treat_unseen_hindi_words_as_subjects(index):
    assert rt.specific_terms("ragi se anaemia mein fayda hota hai kya", index, max_df=60) == ["ragi"]
    assert rt.specific_terms("mera sugar report samjhao", index, max_df=60) == []


def test_ragi_answer_citing_only_the_who_page_is_uncovered(index):
    who = "Anaemia means low haemoglobin. Iron deficiency is the commonest cause of anaemia."
    assert rt.uncovered_terms("Is ragi good for anaemia?", [who], index, max_df=60) == ["ragi"]


def test_citing_the_ragi_passage_covers_it_even_under_another_name(index):
    ragi = "Ragi (finger millet) is rich in iron and calcium."
    assert rt.uncovered_terms("Is ragi good for anaemia?", [ragi], index, max_df=60) == []
    assert rt.uncovered_terms("Is nachni good for anemia?", [ragi], index, max_df=60) == []


def test_supplement_adds_the_chunk_the_dense_search_missed(index):
    vecs = {"ragi1": [1.0, 0.0]}
    found = rt.supplement_candidates(index, "Is ragi good for anaemia?", [1.0, 0.0], lambda ids: {i: vecs[i] for i in ids if i in vecs},
                                     exclude_ids=set(), limit=10, max_df=60)
    assert [pid for pid, _, _ in found] == ["ragi1"] and found[0][2] == pytest.approx(1.0)


def test_supplement_skips_chunks_already_in_the_dense_candidates_and_respects_limit(index):
    fetch = lambda ids: {i: [1.0, 0.0] for i in ids}
    assert rt.supplement_candidates(index, "ragi", [1.0, 0.0], fetch, exclude_ids={"ragi1"}, limit=10) == []
    assert rt.supplement_candidates(index, "ragi", [1.0, 0.0], fetch, exclude_ids=set(), limit=0) == []


def test_supplement_does_nothing_for_a_word_the_knowledge_base_has_never_seen(index):
    assert rt.supplement_candidates(index, "quinoa", [1.0, 0.0], lambda ids: {}, exclude_ids=set(), limit=10) == []


# ---------------------------------------------------------------- retriever wiring
class _Pt:
    def __init__(self, id, vector):
        self.id, self.vector = id, vector


class _Client:
    def retrieve(self, collection, ids, with_payload, with_vectors):
        return [_Pt(i, [1.0, 0.0]) for i in ids]


def test_retriever_turns_supplement_hits_into_search_results(index, monkeypatch):
    monkeypatch.setattr(rt, "get_index", lambda client=None: index)
    out = _rare_term_candidates(_Client(), [1.0, 0.0], "Is ragi good for anaemia?", set(), RerankSettings())
    assert len(out) == 1 and isinstance(out[0], SearchResult) and "finger millet" in out[0].text and out[0].source_id == "icmr"


def test_retriever_supplement_failure_never_breaks_retrieval(monkeypatch):
    def boom(client=None):
        raise RuntimeError("qdrant down")
    monkeypatch.setattr(rt, "get_index", boom)
    assert _rare_term_candidates(_Client(), [1.0, 0.0], "ragi", set(), RerankSettings()) == []


def test_retriever_supplement_can_be_switched_off(index, monkeypatch):
    monkeypatch.setattr(rt, "get_index", lambda client=None: index)
    assert _rare_term_candidates(_Client(), [1.0, 0.0], "ragi", set(), RerankSettings(rare_term_candidates=0)) == []


# ---------------------------------------------------------------- output guard
def _sr(text, title="Doc"):
    return SearchResult(score=0.5, source_id="who", doc_id=title, author="A", site="S", title=title, date="2025",
                        url="https://example.org", heading=None, text=text)


WHO = _sr("Anaemia means low haemoglobin. Iron deficiency is the commonest cause of anaemia.", "WHO Anaemia")
RAGI = _sr("Ragi (finger millet) is rich in iron and calcium.", "Dietary Guidelines")


def _state(retrieved, cited, query="Is ragi good for anaemia?", **extra):
    return {"query": query, "answer": "Ragi is rich in iron and helps anaemia.", "cited_sources": cited,
            "insufficient_data": False, "retrieved": retrieved, **extra}


@pytest.fixture
def guard_index(index, monkeypatch):
    monkeypatch.setattr(rt, "get_index", lambda client=None: index)


def test_guard_replaces_an_answer_whose_subject_is_in_none_of_the_cited_passages(guard_index):
    r = output_guard(_state([WHO], [1]))
    assert r["answer"] == NOT_IN_SOURCES_TEMPLATE.format(terms='"ragi"')
    assert r["cited_sources"] == [] and r["ungrounded_terms"] == ["ragi"]
    assert "iron" not in r["answer"].lower()                      # nothing the model wrote survives


def test_guard_lets_a_grounded_answer_through_untouched(guard_index):
    state = _state([WHO, RAGI], [1, 2])
    assert output_guard(state) == state


def test_only_cited_passages_count_not_merely_retrieved_ones(guard_index):
    r = output_guard(_state([WHO, RAGI], [1]))                    # the ragi passage was retrieved but not cited
    assert r["ungrounded_terms"] == ["ragi"]


def test_guard_names_every_missing_subject(guard_index):
    r = output_guard(_state([WHO], [1], query="Are ragi and quinoa good for anaemia?"))
    assert '"ragi" or "quinoa"' in r["answer"] or '"quinoa" or "ragi"' in r["answer"]


def test_guard_uses_the_standalone_retrieval_query_for_follow_ups(guard_index):
    r = output_guard(_state([WHO], [1], query="what about that?", retrieval_query="Is ragi good for anaemia?"))
    assert r["ungrounded_terms"] == ["ragi"]


def test_guard_skips_calculators_clarifying_questions_and_fallbacks(guard_index):
    assert output_guard(_state([WHO], [1], used_calculator_tool=True))["answer"].startswith("Ragi")
    assert output_guard(_state([WHO], [], needs_more_info=True))["answer"].startswith("Ragi")
    assert output_guard(_state([WHO], [1], insufficient_data=True))["answer"] == og.FALLBACK_PHRASE


def test_guard_with_nothing_retrieved_behaves_exactly_as_before():
    state = {"query": "q", "answer": "a", "cited_sources": [1], "insufficient_data": False}
    assert output_guard(state) == state


def test_guard_fails_open_and_logs_if_the_word_index_is_unavailable(monkeypatch, caplog):
    def boom(client=None):
        raise RuntimeError("qdrant down")
    monkeypatch.setattr(rt, "get_index", boom)
    state = _state([WHO], [1])
    assert output_guard(state) == state
    assert "term-coverage check skipped" in caplog.text


# ---------------------------------------------------------------- tightened rules (after replaying saved eval questions)
def test_verb_and_adverb_forms_are_never_the_subject(index):
    assert rt.specific_terms("I have been suffering and wondering, started mildly", index, max_df=60) == []


def test_long_chatty_messages_are_not_checked(index):
    long_q = "Hello doctor " + "I have had some trouble lately and my family keeps telling me things " * 3 + "is quinoa good?"
    assert len(long_q.split()) > rt.MAX_GUARD_QUESTION_WORDS
    assert rt.uncovered_terms(long_q, ["unrelated text"], index, max_df=60) == []
    assert rt.uncovered_terms("Is quinoa good for me?", ["unrelated text"], index, max_df=60) == ["quinoa"]


def test_message_shows_the_users_own_spelling_not_the_internal_form():
    assert rt.display_forms("What is bacterial vaginosis?", ["vaginosis"]) == ["vaginosis"]
    assert rt.display_forms("Is nachni good for anemia?", ["ragi", "anaemia"]) == ["nachni", "anemia"]
    assert rt.tokens("vaginosis hantavirus") == ["vaginosis", "hantavirus"]          # no mangled plural stripping


def test_retrieval_uses_at_most_the_four_rarest_words(index):
    vecs = {"ragi1": [1.0, 0.0], "dm1": [1.0, 0.0]}
    fetched = []

    def fetch(ids):
        fetched.append(list(ids))
        return {i: vecs[i] for i in ids if i in vecs}
    found = rt.supplement_candidates(index, "ragi diabetes quinoa", [1.0, 0.0], fetch, exclude_ids=set(), limit=10, max_df=60)
    assert {pid for pid, _, _ in found} <= {"ragi1", "dm1"} and len(rt.specific_terms("a b c ragi diabetes", index, 60)) <= 4


def test_guard_message_uses_the_users_word(guard_index):
    r = output_guard(_state([WHO], [1], query="Is nachni good for anaemia?"))
    assert '"nachni"' in r["answer"] and r["ungrounded_terms"] == ["nachni"]


# --- 2026-11-24: false refusals found on ASHA_006 and the 87 retrieval-lab queries ---

def test_words_that_describe_the_question_are_not_subjects(index):
    q = "Why might two sources differ in their recommendations, and which guidance is better?"
    assert rt.specific_terms(q, index, max_df=60) == []
    assert rt.uncovered_terms(q, ["Sodium intake should be limited."], index, max_df=60) == []


def test_who_is_asking_is_not_a_subject_but_the_food_still_is(index):
    assert rt.specific_terms("I'm a vegetarian woman, is ragi good for anaemia?", index, max_df=60) == ["ragi"]
    assert rt.uncovered_terms("I'm a vegetarian girl, is ragi good for anaemia?", ["WHO anaemia page"], index, max_df=60) == ["ragi"]


def test_related_word_forms_count_as_covered_but_short_names_need_an_exact_match(index):
    sleepy = ["Sleepiness during the day can be a sign of poor sleep."]
    assert rt._covered("sleepy", {t for s in sleepy for t in rt.tokens(s)})
    assert rt._covered("immediate", {"immediately"})
    assert not rt._covered("ragi", {"ragged", "ragis"[:4] + "x"})          # 4-letter names: exact match only
    assert not rt._covered("quinoa", {"quinine", "quint"})                   # an unrelated word is not a form of it


def test_us_spellings_fold_to_the_sources_spelling():
    assert rt.tokens("hyperglycemia and dyslipidemia") == ["hyperglycaemia", "dyslipidaemia"]
