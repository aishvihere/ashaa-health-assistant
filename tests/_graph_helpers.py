"""Shared test helpers for invoking graph.app, which now needs a thread_id
(the checkpointer backing the HITL tool-confirmation interrupt requires
one) - see src.agents.graph's docstring for why.
"""
from __future__ import annotations

import uuid

from langgraph.types import Command


def invoke_with_thread(app, input_dict: dict) -> dict:
    """For calls that never hit a tool-call interrupt (no calculator
    involved) - just needs a thread_id, nothing to resume."""
    return app.invoke(input_dict, config={"configurable": {"thread_id": str(uuid.uuid4())}})


def invoke_and_auto_approve(app, input_dict: dict) -> dict:
    """For calls that may hit a tool-call confirmation interrupt - approves
    whatever was proposed, exactly as-is, simulating a user who taps
    "agree" without changing anything. Loops in case of multiple
    sequential tool calls."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = app.invoke(input_dict, config=config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        result = app.invoke(Command(resume={"approved_args": payload["proposed_args"]}), config=config)
    return result
