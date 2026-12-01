"""Input guard: screens the raw query for medical-emergency red flags before
any retrieval happens. Runs first in the graph - a flagged query skips
knowledge_agent entirely and goes straight to a deterministic emergency
response, since this is the one node where a wrong or hedged LLM answer is
unacceptable.

Uses the clinical-grade model (settings.llm.guard_model, currently gpt-4o),
not the cheap chat_model default: a missed emergency is far more costly than
the extra latency/cost of a stronger model on every query.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.agents.state import AgentState
from src.config import get_settings
from src.generation.llm import get_chat_llm
from src.generation.prompts import build_guard_messages

# defining a pydantic schema of our fast llm output to input guard prompt
class EmergencyCheck(BaseModel):
    is_emergency: bool = Field(description="True if the query describes symptoms or a situation "
                                            "that could be a medical emergency needing immediate "
                                            "in-person care or an ambulance, not something "
                                            "answerable with general information.")
    category: str | None = Field(default=None, description="Short label for the emergency type "
                                                              "(e.g. 'cardiac', 'respiratory', "
                                                              "'mental_health_crisis', 'bleeding', "
                                                              "'poisoning', 'unconsciousness'), or "
                                                              "None if is_emergency is False.")


def input_guard(state: AgentState) -> AgentState:
    settings = get_settings()
    query = state["query"]

    llm = get_chat_llm(model=settings.llm.guard_model)
    # earlier user messages (state["history"], loaded by the router) let a vague follow-up such as "it's still
    # there, what do I do now?" be judged together with the red flag it refers to; absent history = unchanged behaviour
    messages = build_guard_messages(query, state.get("history"))
    response: EmergencyCheck = llm.with_structured_output(EmergencyCheck).invoke(messages)

    return {
        **state,
        "is_emergency": response.is_emergency,
        "emergency_category": response.category,
        # input_guard runs exactly once per fresh top-level query - never on
        # a mid-turn Command(resume=...) call, which re-enters the graph at
        # knowledge_agent_confirm, not here - so this is the one place to
        # clear the previous turn's tool-loop state. Without it, a second
        # query on the same thread (same chat session) that follows an
        # earlier tool call finds tool_messages still set from that earlier
        # turn and knowledge_agent_propose wrongly treats this new query as
        # a continuation of that old loop instead of starting fresh.
        "tool_messages": None,
        "tool_results": [],
        "tool_iterations": 0,
        "pending_tool_name": None,
        "pending_tool_args": {},
    }
