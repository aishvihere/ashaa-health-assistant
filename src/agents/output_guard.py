"""Output guard: the last check before an answer leaves the graph, after
knowledge_agent. Deterministic, no LLM call - this only enforces the
structural contract knowledge_agent's own prompt already promises
(insufficient_data / cited_sources / answer must agree with each other), so
there's nothing here that needs another model call to verify.

Does not run on the emergency_response path - that path's answer is already
a fixed, pre-approved template with nothing to validate.

needs_more_info is a third, separate case from insufficient_data: it means
a calculator tool needed an input the user didn't provide, not that the
knowledge base lacked relevant context - FALLBACK_PHRASE doesn't apply and
would be actively wrong there (it talks about "medical information," not
about a missing number), so that case bypasses both checks below.

used_calculator_tool is a fourth case: a calculated answer (BMR/TDEE, macro
split, BMI/body-fat/hydration) is legitimately uncited - it's arithmetic on
numbers the user gave, not a claim from the knowledge base - so the
"confident answer with no citations" contract violation below must not
fire for it. Without this, a correct calculator answer gets wrongly
demoted to FALLBACK_PHRASE, which happened in testing before this check
was added.
"""
from __future__ import annotations

import logging

from src.agents.state import AgentState
from src.generation.prompts import FALLBACK_PHRASE

logger = logging.getLogger(__name__)


CLINICAL_ASK_BACK_QUESTION = (
    "To interpret this safely I need a bit more detail: the actual reading or value with its "
    "units, when and how it was measured, the reference range printed on your report (if any), "
    "and any symptoms, known conditions, or medicines. Could you share those?"
)
URGENT_CARE_LINE = (
    "If you have severe symptoms such as chest pain, difficulty breathing, confusion, fainting, "
    "repeated vomiting or severe weakness, call 112 or go to the nearest emergency room right away."
)
_ASKING_CUES = ("please provide", "please share", "please tell", "please let me know", "i need to know",
                "could you", "can you tell", "can you share", "let me know")
_URGENT_CUES = ("112", "108", "emergency", "urgent", "immediately", "right away")


def _enforce_clinical_ask_back(state: AgentState) -> AgentState:
    """A clinical 'I need more detail' reply must actually ask for it and
    carry an urgent-care pointer. The prompt asks for both, but this is the
    deterministic backstop: add the fixed question if the answer contains no
    question at all, and the fixed urgent-care line if it has no urgency
    cue. Deliberately generic text - it never adds clinical content."""
    answer = state.get("answer", "")
    lowered = answer.lower()
    if "?" not in answer and not any(cue in lowered for cue in _ASKING_CUES):
        answer = f"{answer}\n\n{CLINICAL_ASK_BACK_QUESTION}".strip()
    if not any(cue in answer.lower() for cue in _URGENT_CUES):
        answer = f"{answer}\n\n{URGENT_CARE_LINE}"
    return {**state, "answer": answer} if answer != state.get("answer", "") else state


NOT_IN_SOURCES_TEMPLATE = (
    "I couldn't find information about {terms} in my sources, so I can't answer that from them. You can ask about the "
    "wider topic and I'll answer from what my sources say. For advice about your own situation, please check with a "
    "doctor or dietitian."
)


def _join_terms(terms: list[str]) -> str:
    quoted = [f'"{t}"' for t in terms]          # straight quotes: curly ones turn into mojibake on some consoles/logs
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " or " + quoted[-1]


def _enforce_term_coverage(state: AgentState) -> AgentState:
    """Deterministic grounding backstop. If the question names something specific (a food, a brand, a condition: a word
    that is rare in the knowledge base) and NONE of the cited passages contain it, the answer cannot be grounded about it:
    the model wrote it from general knowledge and the citations only cover the surrounding topic (found 2026-11-24: "Is
    ragi good for anaemia?" answered about ragi, citing a WHO page that never mentions ragi). Such an answer is replaced
    by a fixed message - nothing the model wrote reaches the user. Skipped when there is nothing to check against
    (no retrieved passages), for calculator answers, and if the word index is unavailable (logged; same as before this
    check existed). See src.retrieval.rare_terms for what counts as a specific word."""
    retrieved = state.get("retrieved") or []
    cited = [i for i in state.get("cited_sources", []) if 1 <= i <= len(retrieved)]
    if not retrieved or not cited or state.get("used_calculator_tool", False):
        return state
    query = state.get("retrieval_query") or state.get("query") or ""
    try:
        from src.config import get_settings
        from src.retrieval import rare_terms

        texts = [f"{retrieved[i - 1].title or ''} {retrieved[i - 1].text}" for i in cited]
        missing = rare_terms.uncovered_terms(query, texts, rare_terms.get_index(),
                                             max_df=get_settings().retrieval.rerank.rare_term_max_df)
    except Exception as exc:  # noqa: BLE001 - a broken word index must not take the whole answer path down
        logger.warning("term-coverage check skipped (%s)", type(exc).__name__)
        return state
    if not missing:
        return state
    shown = rare_terms.display_forms(query, missing)
    return {**state, "answer": NOT_IN_SOURCES_TEMPLATE.format(terms=_join_terms(shown)), "cited_sources": [],
            "ungrounded_terms": shown}


def output_guard(state: AgentState) -> AgentState:
    if state.get("needs_more_info", False):
        if state.get("missing_info_kind") == "clinical_detail" and not state.get("used_calculator_tool", False):
            return _enforce_clinical_ask_back(state)
        return state

    insufficient_data = state.get("insufficient_data", False)
    cited_sources = state.get("cited_sources", [])

    if insufficient_data:
        # Force the canonical wording even if the model's free text drifted
        # slightly - insufficient_data is the field callers should trust.
        return {**state, "cited_sources": [], "answer": FALLBACK_PHRASE}

    if not cited_sources and not state.get("used_calculator_tool", False):
        # Contract violation: claims a confident answer but cited nothing to
        # support it. The safe failure here is to decline, not to let an
        # uncited claim through.
        return {
            **state,
            "insufficient_data": True,
            "cited_sources": [],
            "answer": FALLBACK_PHRASE,
        }

    return _enforce_term_coverage(state)
