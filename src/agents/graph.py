"""LangGraph wiring: input -> input_guard -> (emergency_response | knowledge-agent loop -> output_guard) -> output.

input_guard screens the raw query before any retrieval happens, and a
flagged query skips the knowledge agent entirely in favor of a
deterministic emergency_response.

The knowledge agent is three nodes forming a loop, not one node - see
knowledge_agent_hitl's docstring for exactly why (LangGraph replays an
entire node on interrupt() resume, so nothing non-deterministic can
precede the interrupt call within the same node):

  propose -> confirm -> execute -> back to propose (next decision)
     |
     +-> straight to output_guard once a final ClinicalAnswer is produced

This exists because eval found the model silently guesses a missing
calculator input on roughly 1 in 10 calls even with strict schema
enforcement and prompt tightening - a probabilistic failure, not a fixed
one. interrupt()-based confirmation is deterministic: it pauses on every
tool call attempt regardless of model variance, which is why app.invoke(
...) now needs a thread_id in its config - see src.agents.router for the
interrupt/resume contract built on top of this.

remember (src.agents.memory) runs last on both paths and appends the exchange to `history`, which is how a
follow-up question on the same thread_id knows what was said before.

output_guard only sits after the knowledge agent finishes, not after
emergency_response - the emergency template is already fixed and
pre-approved, so there's nothing for it to validate on that path.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from src.agents.emergency_response import emergency_response
from src.agents.input_guard import input_guard
from src.agents.memory import remember
from src.agents.knowledge_agent_hitl import (
    MAX_TOOL_ITERATIONS,
    knowledge_agent_confirm,
    knowledge_agent_execute,
    knowledge_agent_propose,
)
from src.agents.output_guard import output_guard
from src.agents.state import AgentState


def _route_after_guard(state: AgentState) -> str:
    return "emergency_response" if state["is_emergency"] else "knowledge_agent_propose"


def _route_after_propose(state: AgentState) -> str:
    if state.get("pending_tool_name") and state.get("tool_iterations", 0) <= MAX_TOOL_ITERATIONS:
        return "knowledge_agent_confirm"
    return "output_guard"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("input_guard", input_guard)
    graph.add_node("emergency_response", emergency_response)
    graph.add_node("knowledge_agent_propose", knowledge_agent_propose)
    graph.add_node("knowledge_agent_confirm", knowledge_agent_confirm)
    graph.add_node("knowledge_agent_execute", knowledge_agent_execute)
    graph.add_node("output_guard", output_guard)
    graph.add_node("remember", remember)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        _route_after_guard,
        {"emergency_response": "emergency_response", "knowledge_agent_propose": "knowledge_agent_propose"},
    )
    graph.add_edge("emergency_response", "remember")
    graph.add_conditional_edges(
        "knowledge_agent_propose",
        _route_after_propose,
        {"knowledge_agent_confirm": "knowledge_agent_confirm", "output_guard": "output_guard"},
    )
    graph.add_edge("knowledge_agent_confirm", "knowledge_agent_execute")
    graph.add_edge("knowledge_agent_execute", "knowledge_agent_propose")
    graph.add_edge("output_guard", "remember")
    graph.add_edge("remember", END)
    # InMemorySaver: state is lost on process restart, which is fine for
    # now (same "not built for persistence yet" honesty as lab_agent's
    # temp-file handling) - swap for a persistent checkpointer when this
    # actually deploys.
    # The state holds SearchResult objects (for citations). LangGraph's default is to deserialize any type with a warning
    # and to BLOCK unlisted types in a future version, so allow exactly ours (checked: round-trips with no warning).
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=[("src.retrieval.retriever", "SearchResult")]))
    return graph.compile(checkpointer=saver)


app = build_graph()
