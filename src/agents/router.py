"""Top-level request router: dispatches an incoming request - a text query,
an uploaded file, or both - to the right pipeline.

Not a new safety layer of its own: input_guard already runs inside
graph.app for a text-only query, so this only adds the one check that was
actually missing - screening any text that accompanies a FILE upload,
since lab_agent has no safety gate of its own. Running input_guard a second
time on a query that's about to go through graph.app anyway would double
the LLM cost for nothing.

A request with both a flagged-emergency query AND a file skips the file
entirely - a described emergency needs immediate care, not a lab reading.

Tool-call confirmation: a text query that needs a calculator tool pauses
mid-graph (graph.py's checkpointer + knowledge_agent_hitl's interrupt) and
this returns kind="awaiting_confirmation" instead of a final answer,
carrying a thread_id plus the exact proposed tool name/arguments. The
caller resumes the SAME conversation by calling handle_request again with
that thread_id and confirm={"approved_args": {...}} - identical args means
"approved as proposed," different/filled-in values means "corrected or
supplied what was missing." This exists because eval found the model
silently guesses a missing calculator input on roughly 1 in 10 calls even
with strict schema enforcement and prompt tightening - a probabilistic
failure a prompt fix can't reliably close, so the tool call is never
executed before a caller has seen and confirmed its exact arguments.
"""
from __future__ import annotations

import uuid
from typing import Any, Literal, TypedDict

from langgraph.types import Command

from src.agents.conversation_store import get_store
from src.agents.emergency_response import emergency_response
from src.agents.graph import app as knowledge_graph
from src.agents.input_guard import input_guard
from src.agents.lab_agent import analyze_lab_report


class RoutedResult(TypedDict):
    kind: Literal["emergency", "knowledge", "lab_report", "awaiting_confirmation"]
    result: Any


def graph_thread_id(thread_id: str, owner: str | None) -> str:
    """Internal LangGraph thread id. Namespaced by owner so two visitors can never share a conversation, even if one
    of them presents the other's thread_id; the client-visible thread_id is never changed."""
    return f"{owner}:{thread_id}" if owner else thread_id


def _invoke_knowledge_graph(query: str | None, thread_id: str, confirm: dict | None, owner: str | None = None) -> RoutedResult:
    config = {"configurable": {"thread_id": graph_thread_id(thread_id, owner)}}
    store = get_store()
    if confirm is not None:
        state = knowledge_graph.invoke(Command(resume=confirm), config=config)
    else:
        payload = {"query": query}
        if store.enabled:
            # the persistent store is the source of truth for earlier turns (it survives restarts and is per visitor)
            payload["history"] = store.load(owner or "", thread_id)
        state = knowledge_graph.invoke(payload, config=config)

    if "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        return {
            "kind": "awaiting_confirmation",
            "result": {
                "thread_id": thread_id,
                "tool_name": payload["tool_name"],
                "proposed_args": payload["proposed_args"],
            },
        }

    if store.enabled and state.get("history"):
        store.save(owner or "", thread_id, state["history"])

    kind = "emergency" if state.get("is_emergency") else "knowledge"
    return {"kind": kind, "result": state}


def handle_request(
    query: str | None = None,
    file: tuple[bytes, str] | None = None,
    thread_id: str | None = None,
    confirm: dict | None = None,
    owner: str | None = None,
) -> RoutedResult:
    """`owner` identifies the visitor (the API passes its rate-limit identity). It namespaces the conversation so
    memory is private per visitor; None keeps the old single-namespace behaviour (tests, scripts)."""
    if confirm is not None:
        if thread_id is None:
            raise ValueError("confirm requires the thread_id from the awaiting_confirmation response.")
        return _invoke_knowledge_graph(None, thread_id, confirm, owner)

    if file is not None:
        if query:
            store = get_store()
            earlier = store.load(owner or "", thread_id) if (store.enabled and thread_id) else []
            guard_state = input_guard({"query": query, "history": earlier})
            if guard_state["is_emergency"]:
                return {"kind": "emergency", "result": emergency_response(guard_state)}
        return {"kind": "lab_report", "result": analyze_lab_report(*file)}

    if query is None:
        raise ValueError("handle_request requires a query, a file, or both.")

    return _invoke_knowledge_graph(query, thread_id or str(uuid.uuid4()), None, owner)
