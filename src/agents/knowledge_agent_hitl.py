"""Human-in-the-loop knowledge agent, split into three graph nodes rather
than one function with an internal loop:

  knowledge_agent_propose  -> retrieve + ask the model for a tool call or a
                               final answer. Finishes directly if it's a
                               final answer; otherwise stores the proposed
                               tool/args in state and hands off.
  knowledge_agent_confirm  -> ONLY calls interrupt() - nothing precedes it
                               in this node.
  knowledge_agent_execute  -> runs the tool with the confirmed/corrected
                               args, appends the result, loops back to
                               propose for the next decision.

Why three nodes and not one with a loop (which is what this used to be):
LangGraph's interrupt() replays the ENTIRE node function from the start on
resume - so a node that does retrieve() + a fresh LLM call BEFORE calling
interrupt() re-runs that LLM call again on every resume, non-
deterministically. That's invisible when a caller just approves the
proposal as-is (the replayed call tends to propose something close enough
that approving "the same" args still works), but it breaks silently when a
caller corrects one field: the correction gets applied to the replayed
(possibly different) proposal, not the one actually shown to them. Found
this via testing the correction path specifically - the simple-approve path
had already passed. Splitting into nodes means knowledge_agent_confirm's
only content is the interrupt() call itself, so replaying it has nothing
non-deterministic to redo - it just returns the stored resume value.
"""
from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.agents.memory import format_history, rewrite_query
from src.agents.state import AgentState
from src.config import get_settings
from src.generation.llm import get_chat_llm
from src.generation.prompts import build_messages
from src.retrieval.retriever import retrieve
from src.tools.health_metrics import HEALTH_METRIC_TOOLS

MAX_TOOL_ITERATIONS = 4


class ClinicalAnswer(BaseModel):
    answer: str = Field(description="The answer, grounded only in the provided context (or, if "
                                     "needs_more_info is true, a question asking for exactly what "
                                     "is missing). Plain prose only - do not write citation markers "
                                     "like [1] or source numbers into this text; that belongs only "
                                     "in cited_sources.")
    cited_sources: list[int] = Field(default_factory=list, description="Which numbered [n] context blocks were actually used.")
    insufficient_data: bool = Field(default=False, description="True if context didn't have enough to answer and the fallback phrase was used.")
    needs_more_info: bool = Field(default=False, description="True if you are asking the user for a missing input instead of guessing - either a required calculator input, or a clinical detail (reading, units, reference range, context) needed to answer safely.")
    missing_info_kind: Literal["none", "calculator_input", "clinical_detail"] = Field(default="none", description="Only when needs_more_info is true: 'calculator_input' if a required calculator parameter is missing, 'clinical_detail' if a clinical detail (reading, units, reference range, symptoms, context) is missing. Otherwise 'none'.")


_TOOLS = [*HEALTH_METRIC_TOOLS, ClinicalAnswer]
_TOOL_LOOKUP = {t.name: t for t in HEALTH_METRIC_TOOLS}


def _format_tool_result(result: dict) -> str:
    """Deterministic, verified restatement of a calculator tool's actual
    result - not generated text. Found via testing: the final answer's own
    prose transcription of a tool's number is unreliable (correct ~1 in 5
    times in repeated testing; the rest either digit-transposed it or
    reverted to a stale pre-correction value). Appending this, built
    directly from the tool's return value, guarantees the real number is
    always present regardless of what the prose says - same reasoning as
    output_guard forcing FALLBACK_PHRASE rather than trusting the model's
    wording to match it."""
    name = result["tool_name"]
    if name == "calculate_bmr_tdee":
        return (f"BMR: {result['bmr_kcal']} kcal/day, TDEE: {result['tdee_kcal']} kcal/day "
                f"(activity level: {result['activity_level']})")
    if name == "calculate_macro_split":
        return (f"Daily target: {result['daily_calories']} kcal ({result['goal']}) - "
                f"Protein: {result['protein_g']} g, Fat: {result['fat_g']} g, "
                f"Carbohydrates: {result['carbohydrate_g']} g")
    if name == "calculate_body_metrics":
        return (f"BMI: {result['bmi']} ({result['bmi_category']}), "
                f"estimated body fat: {result['estimated_body_fat_pct']}%, "
                f"daily hydration target: {result['daily_hydration_liters']} L")
    return str(result)


def knowledge_agent_propose(state: AgentState) -> AgentState:
    settings = get_settings()
    messages = state.get("tool_messages")
    if messages is None:
        # A fresh turn (tool_messages is only set mid tool-loop). Reset per-turn tool state so an earlier turn on
        # this thread can't leak into this one, then use conversation memory: rewrite a follow-up into a standalone
        # retrieval query and show the model what the user already told it.
        state = {**state, "tools_called": [], "tool_results": [], "tool_iterations": 0}
        history = state.get("history", [])
        retrieval_query = rewrite_query(state["query"], history)
        results = retrieve(retrieval_query)
        messages = build_messages(state["query"], results, format_history(history))
        state = {**state, "retrieval_query": retrieval_query}
    else:
        results = state.get("retrieved", [])

    llm = get_chat_llm(model=settings.llm.clinical_model)
    llm_with_tools = llm.bind_tools(_TOOLS, tool_choice="required", strict=True)
    ai_message: AIMessage = llm_with_tools.invoke(messages)
    messages = [*messages, ai_message]

    final_call = next((c for c in ai_message.tool_calls if c["name"] == "ClinicalAnswer"), None)
    if final_call:
        response = ClinicalAnswer(**final_call["args"])
        tools_called = state.get("tools_called", [])
        tool_results = state.get("tool_results", [])

        answer = response.answer
        if tool_results:
            verified = "\n".join(f"- {_format_tool_result(r)}" for r in tool_results)
            answer = f"{answer}\n\nComputed values (verified):\n{verified}"

        return {
            **state,
            "retrieved": results,
            "answer": answer,
            "cited_sources": response.cited_sources,
            "insufficient_data": response.insufficient_data,
            "needs_more_info": response.needs_more_info,
            "missing_info_kind": response.missing_info_kind if response.needs_more_info else "none",
            "used_calculator_tool": bool(tools_called),
            "tools_called": tools_called,
            # turn finished: clear the mid-loop fields so the next turn on this thread starts fresh
            "tool_messages": None,
            "tool_iterations": 0,
            "pending_tool_name": None,
            "pending_tool_args": {},
        }

    call = ai_message.tool_calls[0]
    return {
        **state,
        "retrieved": results,
        "tool_messages": messages,
        "pending_tool_name": call["name"],
        "pending_tool_args": call["args"],
        "pending_tool_call_id": call["id"],
        "tool_iterations": state.get("tool_iterations", 0) + 1,
    }


def knowledge_agent_confirm(state: AgentState) -> AgentState:
    decision = interrupt({"tool_name": state["pending_tool_name"], "proposed_args": state["pending_tool_args"]})
    return {**state, "tool_confirmation": decision}


def knowledge_agent_execute(state: AgentState) -> AgentState:
    tool_fn = _TOOL_LOOKUP[state["pending_tool_name"]]
    final_args = state["tool_confirmation"]["approved_args"]
    result = tool_fn.invoke(final_args)

    messages = [*state["tool_messages"], ToolMessage(content=str(result), tool_call_id=state["pending_tool_call_id"])]
    tools_called = [*state.get("tools_called", []), state["pending_tool_name"]]
    tool_results = [*state.get("tool_results", []), {"tool_name": state["pending_tool_name"], **result}]
    return {
        **state,
        "tool_messages": messages,
        "tools_called": tools_called,
        "tool_results": tool_results,
        "pending_tool_name": None,
    }
