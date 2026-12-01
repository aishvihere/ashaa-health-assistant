''' defining the state for knowledge agent building forming the base for LangGraph state
- deliberately simple: cause this is for single agent graph( query in, embed, retrieve, answer out)
->> Fields for later
phases (emergency flag, language, routing decision, conversation history)

'''

from __future__ import annotations
from typing import NotRequired, TypedDict

from src.retrieval.retriever import SearchResult

class AgentState(TypedDict):

    query: str
    retrieved: NotRequired[list[SearchResult]]
    answer: NotRequired[str]
    cited_sources: NotRequired[list[int]]
    insufficient_data: NotRequired[bool]
    is_emergency: NotRequired[bool]
    emergency_category: NotRequired[str | None]
    history: NotRequired[list[dict]]   # [{"role": "user"|"assistant", "content": str}] - see src.agents.memory
    retrieval_query: NotRequired[str]  # standalone query actually used for retrieval (differs from `query` on follow-ups)
    ungrounded_terms: NotRequired[list[str]]  # specific words of the question found in none of the cited passages (output_guard)
    needs_more_info: NotRequired[bool]
    missing_info_kind: NotRequired[str]  # "calculator_input" | "clinical_detail" | "none"
    used_calculator_tool: NotRequired[bool]
    tools_called: NotRequired[list[str]]
    tool_confirmations: NotRequired[list[dict]]
    # HITL tool-call loop state - threaded across propose/confirm/execute
    # nodes rather than kept as local variables, specifically so that
    # knowledge_agent_confirm's interrupt() is the FIRST action in its node
    # (nothing non-deterministic precedes it to re-run on resume-replay).
    tool_messages: NotRequired[list]
    tool_results: NotRequired[list[dict]]
    pending_tool_name: NotRequired[str | None]
    pending_tool_args: NotRequired[dict]
    pending_tool_call_id: NotRequired[str]
    tool_confirmation: NotRequired[dict]
    tool_iterations: NotRequired[int]