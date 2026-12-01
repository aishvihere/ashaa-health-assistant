"""Conversation memory: what is kept from earlier turns and how it is used.

State carries `history`, a list of {"role": "user" | "assistant", "content": str}, appended after every
answered turn (including emergency turns and "I need more detail" questions, so a reply like "it's 280
fasting, no diabetes" has something to attach to). The graph's checkpointer keeps it per thread_id.

Two uses, both deliberately narrow:
  1. rewrite_query(): turns a context-dependent follow-up ("What foods should I include?") into a standalone
     search query ("foods to raise iron for a 25-year-old vegetarian woman with haemoglobin 10.2 g/dL"), so
     retrieval finds the right documents. Only called when there IS history.
  2. format_history(): a short transcript placed in the prompt so the model knows what the user already told
     it (age, diet, values) and doesn't ask again. The system prompt states that earlier assistant answers are
     NOT a source of medical facts - claims must still come from the retrieved context.

Bounded on purpose: the stored history keeps the last MAX_STORED messages, the prompt shows the last
PROMPT_EXCHANGES exchanges, and each assistant answer is truncated in the prompt.
"""
from __future__ import annotations

MAX_STORED = 12          # messages kept in state (6 exchanges)
PROMPT_EXCHANGES = 3     # exchanges shown to the model
ANSWER_CHARS = 700       # assistant answer truncation inside the prompt
STORE_CHARS = 2500       # hard cap per stored message

REWRITE_PROMPT = (
    "Rewrite the user's LATEST message as one standalone search query for a medical knowledge base, using the "
    "conversation only to resolve what it refers to. Keep every clinical fact the user stated that matters "
    "(age, sex, pregnancy, diet, lab values with units, symptoms, conditions). Do not answer the question and do "
    "not add facts that were not stated. If the latest message is already self-contained, return it unchanged. "
    "Output only the query text."
)


def append_turn(history: list[dict] | None, query: str, answer: str) -> list[dict]:
    """Returns a NEW list with this exchange added (state values must not be mutated in place)."""
    new = [*(history or []), {"role": "user", "content": query[:STORE_CHARS]},
           {"role": "assistant", "content": answer[:STORE_CHARS]}]
    return new[-MAX_STORED:]


def recent(history: list[dict] | None) -> list[dict]:
    return (history or [])[-2 * PROMPT_EXCHANGES:]


def format_history(history: list[dict] | None) -> str:
    """Prompt-ready transcript of the last few exchanges ('' when there is none)."""
    lines = []
    for m in recent(history):
        text = m["content"].strip().replace("\n", " ")
        if m["role"] == "assistant" and len(text) > ANSWER_CHARS:
            text = text[:ANSWER_CHARS].rstrip() + " ..."
        lines.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines)


def rewrite_query(query: str, history: list[dict] | None, llm=None) -> str:
    """Standalone retrieval query. With no history the query is returned untouched and no model call is made.
    Any failure falls back to the original query - memory must never break answering."""
    if not history:
        return query
    try:
        if llm is None:
            from src.config import get_settings
            from src.generation.llm import get_chat_llm

            llm = get_chat_llm(model=get_settings().llm.clinical_model)
        out = llm.invoke([("system", REWRITE_PROMPT),
                          ("human", f"Conversation so far:\n{format_history(history)}\n\nLatest message: {query}")])
        text = (getattr(out, "content", out) or "").strip().strip('"')
        return text if 3 <= len(text) <= 600 else query
    except Exception:  # noqa: BLE001
        return query


def remember(state: dict) -> dict:
    """Graph node that runs last on every path: stores this exchange (what the user actually saw, i.e. after the
    output guard / fixed emergency template) in `history`."""
    return {**state, "history": append_turn(state.get("history"), state["query"], state.get("answer", ""))}
