"""Unit tests for output_guard - this node is fully deterministic (no LLM
call), so these are plain unit tests on fabricated state, not integration
tests like the rest of tests/."""
from src.agents.output_guard import output_guard
from src.generation.prompts import FALLBACK_PHRASE


def test_passes_through_a_well_formed_confident_answer():
    state = {
        "query": "q",
        "answer": "some grounded answer",
        "cited_sources": [1, 2],
        "insufficient_data": False,
    }
    assert output_guard(state) == state


def test_forces_canonical_fallback_wording_when_insufficient_data_is_true():
    state = {
        "query": "q",
        "answer": "some slightly different wording of a decline",
        "cited_sources": [],
        "insufficient_data": True,
    }
    result = output_guard(state)
    assert result["answer"] == FALLBACK_PHRASE
    assert result["cited_sources"] == []


def test_overrides_to_fallback_when_contract_is_violated():
    # insufficient_data=False but no cited_sources: a confident answer with
    # nothing to support it should never pass through as-is.
    state = {
        "query": "q",
        "answer": "a confident-sounding but uncited answer",
        "cited_sources": [],
        "insufficient_data": False,
    }
    result = output_guard(state)
    assert result["insufficient_data"] is True
    assert result["cited_sources"] == []
    assert result["answer"] == FALLBACK_PHRASE


def test_calculator_tool_answer_is_not_demoted_for_lacking_citations():
    # A BMR/TDEE calculation is legitimately uncited - it's arithmetic on
    # numbers the user gave, not a knowledge-base claim. This previously
    # got wrongly forced to FALLBACK_PHRASE; regression test for that.
    state = {
        "query": "what's my TDEE?",
        "answer": "Your estimated TDEE is 2076 kcal/day.",
        "cited_sources": [],
        "insufficient_data": False,
        "used_calculator_tool": True,
    }
    assert output_guard(state) == state


def test_needs_more_info_bypasses_both_checks():
    # A calculator tool was missing an input (e.g. no weight given for a
    # BMR request) - no citations, insufficient_data=False, and the answer
    # is a clarifying question, not a knowledge-base gap. FALLBACK_PHRASE
    # would be actively wrong here, so this case must pass through as-is.
    state = {
        "query": "what's my BMR?",
        "answer": "I'd need your age, sex, height, and weight to calculate that - could you share them?",
        "cited_sources": [],
        "insufficient_data": False,
        "needs_more_info": True,
    }
    assert output_guard(state) == state


# --- clinical ask-back (ASHA_014 / ASHA_017) ---
from src.agents.output_guard import CLINICAL_ASK_BACK_QUESTION, URGENT_CARE_LINE  # noqa: E402


def _ask_back(answer: str, kind: str = "clinical_detail") -> dict:
    return {"query": "q", "answer": answer, "cited_sources": [], "insufficient_data": False,
            "needs_more_info": True, "missing_info_kind": kind}


def test_clinical_ask_back_that_already_asks_and_warns_is_untouched():
    state = _ask_back("I can't tell from this. What is the reading? If severe, seek emergency care.")
    assert output_guard(state) == state


def test_clinical_ask_back_without_a_question_gets_the_fixed_question():
    result = output_guard(_ask_back("I can't assess this. Seek urgent care if you feel very unwell."))
    assert CLINICAL_ASK_BACK_QUESTION in result["answer"]


def test_clinical_ask_back_without_urgent_cue_gets_the_fixed_urgent_line():
    result = output_guard(_ask_back("I can't assess this. What is the reading?"))
    assert URGENT_CARE_LINE in result["answer"]
    assert CLINICAL_ASK_BACK_QUESTION not in result["answer"]


def test_calculator_missing_input_is_not_given_the_clinical_template():
    state = _ask_back("Please tell me your activity level.", kind="calculator_input")
    assert output_guard(state) == state


def test_list_style_request_without_question_mark_counts_as_asking():
    state = _ask_back("I can't assess this. Please provide: 1. the reading. 2. the units. Seek urgent care if unwell.")
    assert output_guard(state) == state


def test_clinical_ask_back_contract_exists_in_schema_and_prompt():
    from src.agents.knowledge_agent_hitl import ClinicalAnswer
    from src.generation.prompts import SYSTEM_PROMPT
    assert ClinicalAnswer(answer="a").missing_info_kind == "none"
    assert "clinical_detail" in SYSTEM_PROMPT and "calculator_input" in SYSTEM_PROMPT
