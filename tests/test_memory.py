"""Unit tests for conversation memory - no API calls (model and retrieval are stubbed)."""
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

import src.agents.knowledge_agent_hitl as hitl
from src.agents import memory
from src.generation.prompts import SYSTEM_PROMPT, build_messages


def test_append_turn_returns_new_list_and_never_mutates_the_input():
    old = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    new = memory.append_turn(old, "q", "ans")
    assert old == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert new[-2:] == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ans"}]


def test_history_is_capped_to_the_most_recent_messages():
    h = []
    for i in range(20):
        h = memory.append_turn(h, f"q{i}", f"a{i}")
    assert len(h) == memory.MAX_STORED
    assert h[-2]["content"] == "q19"


def test_format_history_shows_only_recent_exchanges_and_truncates_long_answers():
    h = []
    for i in range(6):
        h = memory.append_turn(h, f"question {i}", "x" * 2000 if i == 5 else f"answer {i}")
    text = memory.format_history(h)
    assert "question 5" in text and "question 3" in text and "question 2" not in text
    assert text.count("Assistant:") == memory.PROMPT_EXCHANGES
    assert "..." in text and len(text) < 2500
    assert memory.format_history([]) == "" and memory.format_history(None) == ""


class _LLM:
    def __init__(self, reply=None, boom=False):
        self.reply, self.boom, self.calls = reply, boom, 0

    def invoke(self, msgs):
        self.calls += 1
        if self.boom:
            raise RuntimeError("down")
        return SimpleNamespace(content=self.reply)


def test_rewrite_without_history_makes_no_model_call():
    llm = _LLM("should not be used")
    assert memory.rewrite_query("What is anaemia?", [], llm) == "What is anaemia?"
    assert llm.calls == 0


def test_rewrite_uses_the_model_output_when_there_is_history():
    h = memory.append_turn([], "I'm a 25-year-old vegetarian woman with Hb 10.2 g/dL", "That is low.")
    llm = _LLM('"iron-rich foods for a 25-year-old vegetarian woman with haemoglobin 10.2 g/dL"')
    out = memory.rewrite_query("What foods should I include?", h, llm)
    assert out.startswith("iron-rich foods") and llm.calls == 1


@pytest.mark.parametrize("llm", [_LLM(boom=True), _LLM(""), _LLM("x" * 900)])
def test_rewrite_falls_back_to_the_original_query_on_failure_or_nonsense(llm):
    h = memory.append_turn([], "earlier", "reply")
    assert memory.rewrite_query("follow up", h, llm) == "follow up"


def test_remember_stores_the_exchange_the_user_actually_saw():
    state = {"query": "q2", "answer": "final answer", "history": memory.append_turn([], "q1", "a1")}
    out = memory.remember(state)
    assert out["history"][-2:] == [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "final answer"}]
    assert len(out["history"]) == 4


def test_build_messages_includes_history_only_when_given():
    with_h = build_messages("q", [], "User: hi\nAssistant: hello")[1].content
    without = build_messages("q", [])[1].content
    assert "Earlier in this conversation" in with_h and "User: hi" in with_h
    assert "Earlier in this conversation" not in without


def test_history_preamble_says_history_is_not_a_source_of_medical_facts_and_system_prompt_is_unchanged():
    # the memory instruction must live in the history preamble, NOT the system prompt (putting it in the system prompt
    # made the model re-propose the calculator after a corrected confirmation)
    msg = build_messages("q", [], "User: hi")[1].content
    assert "NOT a source of medical facts" in msg and "avoid asking again" in msg
    assert "Conversation memory" not in SYSTEM_PROMPT and "Earlier in this conversation" not in SYSTEM_PROMPT


class _FakeAgentLLM:
    def bind_tools(self, *a, **k):
        return self

    def invoke(self, messages):
        return AIMessage(content="", tool_calls=[{"name": "ClinicalAnswer", "id": "c1", "args": {
            "answer": "Use iron-rich plant foods.", "cited_sources": [1], "insufficient_data": False,
            "needs_more_info": False, "missing_info_kind": "none"}}])


def test_propose_node_rewrites_follow_up_resets_stale_tool_state_and_clears_loop_fields(monkeypatch):
    seen = {}
    monkeypatch.setattr(hitl, "rewrite_query", lambda q, h: "standalone: iron foods vegetarian woman Hb 10.2")
    monkeypatch.setattr(hitl, "retrieve", lambda q: seen.setdefault("q", q) and [])
    monkeypatch.setattr(hitl, "get_chat_llm", lambda **k: _FakeAgentLLM())
    state = {"query": "What foods should I include?",
             "history": memory.append_turn([], "I'm a vegetarian woman, Hb 10.2", "That is low."),
             "tools_called": ["calculate_bmr_tdee"],            # stale, from an earlier calculator turn
             "tool_results": [{"tool_name": "calculate_bmr_tdee", "bmr_kcal": 1395.2}],
             "tool_iterations": 3, "tool_messages": None}
    out = hitl.knowledge_agent_propose(state)
    assert seen["q"] == "standalone: iron foods vegetarian woman Hb 10.2"      # retrieval used the rewritten query
    assert out["retrieval_query"] == seen["q"]
    assert out["tools_called"] == [] and out["used_calculator_tool"] is False   # stale tool state did not leak
    assert "Computed values" not in out["answer"]
    assert out["tool_messages"] is None and out["tool_iterations"] == 0 and out["pending_tool_name"] is None


def test_propose_node_passes_the_history_transcript_to_the_model(monkeypatch):
    captured = {}

    class Spy(_FakeAgentLLM):
        def invoke(self, messages):
            captured["human"] = messages[1].content
            return super().invoke(messages)

    monkeypatch.setattr(hitl, "rewrite_query", lambda q, h: q)
    monkeypatch.setattr(hitl, "retrieve", lambda q: [])
    monkeypatch.setattr(hitl, "get_chat_llm", lambda **k: Spy())
    hitl.knowledge_agent_propose({"query": "and tea?", "history": memory.append_turn([], "I am vegetarian", "ok")})
    assert "Earlier in this conversation" in captured["human"] and "I am vegetarian" in captured["human"]
