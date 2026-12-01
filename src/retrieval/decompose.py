"""Query decomposition for open-ended "what could explain this?" questions.

Why it exists (ASHA_002): "I'm tired and dizzy ... could it be a nutritional deficiency? What are the possible
explanations?" retrieved six passages, all about anaemia and iron, because the question's own wording is nutritional.
The knowledge base does hold the other causes (thyroid, sleep, depression, dehydration, low blood pressure) and the
warning signs - no query ever asked for them. A single embedding of a multi-part question lands near its most
specific part.

What it does: only for questions that ask for possible causes/explanations (a cheap regex decides, so ordinary
questions make no extra model call and behave exactly as before), a small model writes up to `max_subqueries`
short search queries that cover OTHER cause families and the urgent warning signs. The retriever searches each one,
pools the candidates, lets the usual reranker score them against the user's ORIGINAL question, and then makes sure
each search contributes to the final passages (see retriever._diversify).

Never raises: any failure means "no sub-queries" and retrieval proceeds as before.
"""
from __future__ import annotations

import logging
import re

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Questions that ask for a set of possible causes rather than a fact. Deliberately narrow: a false positive only
# costs one cheap call, but a very broad trigger would change retrieval for questions that work fine today.
_TRIGGER = re.compile(
    r"possible\s+(?:explanations?|causes?|reasons?|conditions?)"
    r"|what\s+(?:could|might|may)\s+(?:be\s+)?(?:causing|the\s+cause|explain|behind|wrong)"
    r"|(?:causes?|reasons?|explanations?)\s+(?:of|for|behind)\s+(?:my|these|this|the)\b"
    r"|could\s+(?:this|it|these|that)\s+be\b"
    r"|why\s+(?:am\s+i|do\s+i|have\s+i|does\s+my)\s+(?:feel|feeling|getting|have|having|always|so)\b"
    r"|differential",
    re.IGNORECASE,
)

DECOMPOSE_PROMPT = (
    "You help a medical search engine find passages that answer a question asking for possible explanations of "
    "symptoms. The user's own question is searched as it is. Write exactly {n} ADDITIONAL short search queries "
    "(5-14 words each, plain medical wording, keeping the user's main symptoms in each), in this order: "
    "1) the most common OTHER causes of the same symptoms that the question did not name - name two or three "
    "(for example an underactive thyroid, poor sleep, depression or anxiety, dehydration or low blood pressure, "
    "low blood sugar, medicines); "
    "2) the warning signs or red flags with these symptoms that mean the person needs urgent medical care. "
    "If only one query is allowed, write query 1. Do not write treatment or dosage queries. If the question is "
    "about one specific named condition, a drug, a lab value or any single fact rather than a set of possible "
    "causes, return an empty list."
)


class _Subqueries(BaseModel):
    queries: list[str]


def wants_decomposition(query: str) -> bool:
    return bool(query) and _TRIGGER.search(query) is not None


def decompose_query(query: str, model: str | None = None, max_subqueries: int = 2, llm=None) -> list[str]:
    """Extra search queries for a causes/explanations question, or [] (not that kind of question, or any failure)."""
    if max_subqueries <= 0 or not wants_decomposition(query):
        return []
    try:
        if llm is None:
            from src.generation.llm import get_chat_llm

            llm = get_chat_llm(model=model).with_structured_output(_Subqueries)
        out = llm.invoke([("system", DECOMPOSE_PROMPT.format(n=max_subqueries)), ("human", query)])
        seen, cleaned = {query.strip().lower()}, []
        for q in out.queries:
            q = " ".join(str(q).split())
            if 3 <= len(q) <= 200 and q.lower() not in seen:
                seen.add(q.lower())
                cleaned.append(q)
        return cleaned[:max_subqueries]
    except Exception as exc:  # noqa: BLE001 - an optional improvement, never a dependency
        logger.warning("query decomposition skipped (%s)", type(exc).__name__)
        return []
