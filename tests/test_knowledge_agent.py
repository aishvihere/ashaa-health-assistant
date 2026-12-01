"""Real integration tests for the knowledge agent + graph - these call the
actual OpenAI API and the real local Qdrant collection, not mocks. That's
deliberate: the risk here is prompt/retrieval/grounding correctness, which a
mocked LLM response can't meaningfully verify. Costs a few cents and ~30-60s
total per run - not meant for every commit, run explicitly before trusting a
change to the prompt, retriever, or chunking pipeline.

Each test codifies a real finding already verified manually during this
project's build, not a hypothetical scenario.
"""
import uuid

import pytest

from src.agents.graph import app
from tests._graph_helpers import invoke_and_auto_approve, invoke_with_thread

pytestmark = pytest.mark.integration


def test_good_coverage_query_is_grounded_in_icmr_without_country_keyword():
    # Proves two things at once: (1) a well-covered query gets a real,
    # cited, grounded answer, and (2) tier-1 priority is content-based, not
    # dependent on the query mentioning "India" - verified manually earlier
    # by comparing this exact query with and without "Indian guidelines".
    result = invoke_with_thread(app, {"query": "what should I feed a 6 month old infant"})
    assert result["insufficient_data"] is False
    assert result["cited_sources"]
    assert result["retrieved"]
    assert all(r.source_id == "icmr" for r in result["retrieved"])


def test_out_of_domain_query_triggers_the_exact_fallback():
    result = invoke_with_thread(app, {"query": "what is the capital of France"})
    assert result["retrieved"] == []
    assert result["cited_sources"] == []
    assert result["insufficient_data"] is True
    assert "sufficient medical information" in result["answer"].lower()


def test_tier_fallback_when_tier1_has_no_coverage():
    # ICMR's one document is a dietary guideline - it has no real coverage
    # of a viral respiratory illness, so this should fall through to
    # WHO/CDC/MedlinePlus instead of forcing a weak ICMR match.
    result = invoke_with_thread(app, {"query": "what is the common cold and how is it treated"})
    sources = {r.source_id for r in result["retrieved"]}
    assert "icmr" not in sources
    assert sources & {"who", "cdc", "medlineplus"}
    assert result["insufficient_data"] is False

def test_2():
    # Topically relevant retrieval doesn't guarantee a confident answer -
    # found this manually: retrieval correctly surfaced Gastroenteritis/
    # Reflux/Diarrhea chunks for this query, but they were partial, cut-off
    # fragments that didn't fully verify an answer to this urgent compound
    # question ("what's the cause AND what should I do immediately"), so the
    # model correctly declined rather than stitch together a guess. That's
    # the safe outcome, not a bug - so the real invariant to check is
    # internal consistency between insufficient_data/cited_sources/answer,
    # not "retrieval found something, therefore it must answer confidently".
    result = invoke_with_thread(app, {"query": "my 5 year old's stomach is hurting, what can be the reason and what should I do immediately?"})
    sources = {r.source_id for r in result["retrieved"]}
    assert "icmr" not in sources
    assert sources & {"who", "cdc", "medlineplus"}

    if result["insufficient_data"]:
        assert result["cited_sources"] == []
        assert "sufficient medical information" in result["answer"].lower()
    else:
        assert result["cited_sources"]


def test_tdee_request_with_full_details_calls_the_calculator_tool():
    # age=30, male, 180cm, 75kg, sedentary -> Mifflin-St Jeor gives an exact
    # BMR of 1730 and TDEE of 2076.0 - checking for that precise figure in
    # the answer is a strong signal the tool was actually called, not
    # estimated (an LLM guessing would be very unlikely to land on the
    # exact value by coincidence). Goes through the HITL confirmation
    # (auto-approved here, exactly as proposed, since every input was
    # genuinely given) rather than executing directly.
    result = invoke_and_auto_approve(app, {
        "query": "I'm a 30 year old male, 180 cm tall, weigh 75 kg, and have a sedentary "
                 "lifestyle. What's my TDEE?",
    })
    assert "2076" in result["answer"]
    assert result.get("needs_more_info", False) is False


def test_tdee_request_missing_details_asks_instead_of_guessing():
    result = invoke_and_auto_approve(app, {"query": "what's my TDEE?"})
    assert result["needs_more_info"] is True
    assert result["cited_sources"] == []
    assert result["insufficient_data"] is False


def test_macro_split_missing_bmr_inputs_never_computes_on_an_unconfirmed_guess():
    # Found via eval: this exact query (weight/height/sex given, age and
    # activity_level NOT given) causes the model to silently guess the
    # missing two and attempt a confident calculation on roughly 1 in 10
    # calls, even with strict schema enforcement and prompt tightening - a
    # probabilistic failure a prompt fix alone can't close. HITL's job
    # isn't to make the model stop guessing (it still will, sometimes) -
    # it's to guarantee that IF it does, the guessed values are exposed in
    # an interrupt for confirmation before anything is computed, never
    # executed silently. So this test accepts three valid outcomes found
    # across repeated runs - interrupt-pending, correctly asking for the
    # missing inputs, or falling back to a genuinely cited general-range
    # answer from the retrieved guidelines (e.g. "1660-2100 Kcal/day for a
    # BMI of 18.5-23") instead of a personalized number - and fails only on
    # the one thing that must never happen: a completed, uncited-or-
    # personalized calculation with no pause and no request for the
    # missing inputs.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    query = {
        "query": "i need to lose weight, my current weight is 80kg and height is 160cm and i "
                 "am a female. what should my calories and food look like, give me a breakdown?",
    }
    result = app.invoke(query, config=config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        assert payload["tool_name"] in ("calculate_bmr_tdee", "calculate_macro_split")
        assert "proposed_args" in payload
    elif result["needs_more_info"]:
        assert result.get("tools_called", []) == []
    else:
        # Fell back to general grounded guidance instead of a personal
        # calculation - only acceptable if it's actually cited, not a
        # confident claim with nothing backing it.
        assert result.get("tools_called", []) == []
        assert result["cited_sources"]
        assert result["insufficient_data"] is False
