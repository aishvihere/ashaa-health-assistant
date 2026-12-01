"""BM25 sparse vectors for Qdrant hybrid search - no extra dependencies.

Documents are stored as BM25 term-frequency weights (saturation + length
normalisation); the collection's IDF modifier (Modifier.IDF) multiplies by
inverse document frequency at query time, and queries carry weight 1.0 per
unique term. Together that is standard BM25 (k1=1.2, b=0.75).

Tokeniser: lower-case alphanumerics keeping decimals (so "13.5" and "2.5"
survive), a small stop-word list, and a light plural stripper. Units such as
"ng/mL" become the tokens "ng" and "ml". Term ids are crc32 hashes (stable
across processes; collisions inside one vector are summed).
"""
from __future__ import annotations

import re
import zlib
from collections import Counter

K1, B = 1.2, 0.75
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = set(
    "a an and are as at be but by for from has have he her his how i if in is it its me my no not of on or our she so than that the their "
    "them then there these they this to up us was we were what when where which who why will with you your do does did can could should would "
    "may might also into about over under between during after before more most other some such only own same very just".split()
)


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in _STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss") and not t.endswith("us"):
            t = t[:-1]
        out.append(t)
    return out


def _tid(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def doc_vector(tokens: list[str], avg_len: float) -> tuple[list[int], list[float]]:
    tf = Counter(tokens)
    n = max(len(tokens), 1)
    acc: dict[int, float] = {}
    for tok, f in tf.items():
        w = f * (K1 + 1) / (f + K1 * (1 - B + B * n / avg_len))
        i = _tid(tok)
        acc[i] = acc.get(i, 0.0) + w
    idx = sorted(acc)
    return idx, [round(acc[i], 5) for i in idx]


def query_vector(text: str) -> tuple[list[int], list[float]]:
    ids = sorted({_tid(t) for t in tokenize(text)})
    return ids, [1.0] * len(ids)
