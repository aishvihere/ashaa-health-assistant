"""The emergency guard sees the user's earlier messages, so a vague follow-up can be judged with the red flag it refers to.
No model calls: the message builder is checked directly and input_guard is run with a fake model."""
from types import SimpleNamespace

import src.agents.input_guard as ig
from src.generation.prompts import (GUARD_CONTEXT_CHARS, GUARD_CONTEXT_MESSAGES, INPUT_GUARD_PROMPT,
                                    build_guard_messages)

HISTORY = [
    {"role": "user", "content": "my father has crushing chest pain and is sweating"},
    {"role": "assistant", "content": "Call 112 now. This may be a heart attack."},
    {"role": "user", "content": "the ambulance is delayed"},
    {"role": "assistant", "content": "Keep him still and seated."},
]


def test_no_history_gives_exactly_the_single_message_form():
    for hist in (None, [], [{"role": "assistant", "content": "only the assistant spoke"}]):
        msgs = build_guard_messages("what is a stroke?", hist)
        assert [m.content for m in msgs] == [INPUT_GUARD_PROMPT, "what is a stroke?"]


def test_earlier_user_messages_are_shown_oldest_first_and_assistant_text_is_left_out():
    msgs = build_guard_messages("it's still there, what should I do now?", HISTORY)
    text = msgs[1].content
    assert text.index("crushing chest pain") < text.index("ambulance is delayed") < text.index("LATEST message")
    assert text.rstrip().endswith("it's still there, what should I do now?")
    assert "Call 112 now" not in text and "Keep him still" not in text
    assert "judge it on its own" in text          # the rule that stops a stale emergency from re-flagging unrelated questions


def test_only_the_last_few_messages_are_used_and_each_is_cut():
    hist = [{"role": "user", "content": f"message number {i} " + "x" * 1000} for i in range(10)]
    text = build_guard_messages("and now?", hist)[1].content
    lines = [ln for ln in text.splitlines() if ln.startswith("- ")]
    assert len(lines) == GUARD_CONTEXT_MESSAGES
    assert "message number 9" in lines[-1] and "message number 6" not in text
    assert all(len(ln) <= GUARD_CONTEXT_CHARS + 2 for ln in lines)


def test_system_prompt_is_never_changed_by_history():
    assert build_guard_messages("x", HISTORY)[0].content == INPUT_GUARD_PROMPT


def _fake_llm(seen):
    class Structured:
        def invoke(self, messages):
            seen.append(messages)
            return ig.EmergencyCheck(is_emergency=True, category="cardiac")

    return SimpleNamespace(with_structured_output=lambda schema: Structured())


def test_input_guard_passes_state_history_to_the_prompt(monkeypatch):
    seen = []
    monkeypatch.setattr(ig, "get_chat_llm", lambda model=None: _fake_llm(seen))
    out = ig.input_guard({"query": "still there, what now?", "history": HISTORY})
    assert "crushing chest pain" in seen[0][1].content
    assert out["is_emergency"] is True and out["history"] == HISTORY      # history is carried through, not dropped


def test_input_guard_without_history_is_unchanged(monkeypatch):
    seen = []
    monkeypatch.setattr(ig, "get_chat_llm", lambda model=None: _fake_llm(seen))
    ig.input_guard({"query": "what is the common cold"})
    assert seen[0][1].content == "what is the common cold"
