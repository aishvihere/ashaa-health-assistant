"""Deterministic emergency response - no LLM call. input_guard has already
flagged the query by the time this runs, so what's needed is a guaranteed-
correct fixed message, not a generated one: this is the one place in the
project where LLM creativity is the wrong tool, not just an unnecessary one.

Numbers verified against official Govt of India sources (DEPWD, India.gov.in):
112 (national emergency), 108 (ambulance), KIRAN 1800-599-0019 (mental health,
24x7, toll-free, 13 languages).
"""
from __future__ import annotations

from src.agents.state import AgentState

EMERGENCY_MESSAGE = (
    "This may be a medical emergency. Please call 112 (India's national emergency number) "
    "or 108 (ambulance) right now, or go to the nearest emergency room immediately. "
    "I'm not able to safely help with this here - please get in-person medical help without delay."
)

MENTAL_HEALTH_CRISIS_MESSAGE = (
    "It sounds like you may be going through something very difficult right now, and you "
    "deserve real support for it. Please call the KIRAN mental health helpline on "
    "1800-599-0019 (toll-free, 24x7, multiple languages) to talk to someone right now. "
    "If you or someone else is in immediate physical danger, also call 112 or go to the "
    "nearest emergency room."
)


def emergency_response(state: AgentState) -> AgentState:
    message = (
        MENTAL_HEALTH_CRISIS_MESSAGE
        if state.get("emergency_category") == "mental_health_crisis"
        else EMERGENCY_MESSAGE
    )
    return {
        **state,
        "answer": message,
        "cited_sources": [],
        "insufficient_data": False,
    }
