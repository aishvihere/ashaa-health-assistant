"""Lab part 2: a different, faster reranker model + a soft authority prior (computed offline from stored scores).

    python evaluation/retrieval_lab/run_lab2.py --workers 6

1. Rerank dense top-20 with gpt-4o (temperature 0; a different model family from the gpt-6.1-sol judge and from the
   gpt-6-luna reranker of part 1), storing the score of EVERY candidate.
2. Build variants offline from those scores:
     r4o               top 6 by relevance score
     r4o_prior_X       top 6 by (score + authority bonus): tier 1 gets +X, tier 2 +X/2, tier 3 +0
     r4o_gate_prior_1  as prior_1 but chunks scoring < 4 are dropped (list may be shorter than 6)
3. Pool new picks, have the judge grade only (query, chunk) pairs not graded before, and compare.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE), str(ROOT / "evaluation" / "asha20")):
    if p not in sys.path:
        sys.path.insert(0, p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import run_lab as L  # noqa: E402
from queries import ALL  # noqa: E402
from variants import RERANK_PROMPT, _Scores, dense  # noqa: E402

MODEL = "gpt-4o"
BONUSES = (0.5, 1.0, 2.0)


def score_4o(query: str, cands: list[dict]) -> list[float]:
    from src.generation.llm import get_chat_llm

    block = "\n\n".join(f"[{i}] ({c['title']}) {c['text'][:650]}" for i, c in enumerate(cands, start=1))
    llm = get_chat_llm(model=MODEL).with_structured_output(_Scores)
    for attempt in range(3):
        try:
            out = llm.invoke([("system", RERANK_PROMPT), ("human", f"Question: {query}\n\nPassages:\n{block}")])
            by = {it.id: it.score for it in out.scores}
            return [float(by.get(i, 0)) for i in range(1, len(cands) + 1)]
        except Exception:  # noqa: BLE001
            if attempt == 2:
                raise
    return []


def main() -> None:
    from src.generation.llm import get_embeddings

    workers = 6
    cache = L._load("rerank4o.json")
    todo = [q for q in ALL if q not in cache]
    emb = get_embeddings()
    vecs = {}
    for i in range(0, len(todo), 48):
        chunk = todo[i:i + 48]
        for q, v in zip(chunk, emb.embed_documents([ALL[q] for q in chunk])):
            vecs[q] = v

    def one(q):
        t = time.perf_counter()
        c20 = dense(vecs[q], 20)
        s = score_4o(ALL[q], c20)
        return q, {"cands": c20, "scores": s, "sec": round(time.perf_counter() - t, 2)}

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for n, (q, r) in enumerate(ex.map(one, todo), start=1):
            cache[q] = r
            if n % 15 == 0 or n == len(todo):
                print(f"  reranked {n}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)
    L._save("rerank4o.json", cache)

    def pick(c20, scores, bonus=0.0, gate=None, k=6):
        rows = []
        for c, s in zip(c20, scores):
            if gate is not None and s < gate:
                continue
            b = bonus if c["tier"] == 1 else bonus / 2 if c["tier"] == 2 else 0.0
            rows.append((s + b, s, c))
        rows.sort(key=lambda r: (-r[0], -r[1]))
        return [{**c, "rerank": s} for _, s, c in rows[:k]]

    variants = L._load("variants.json")
    judged = L._load("judgments.json")
    new = {}
    for q, r in cache.items():
        d = {"r4o": pick(r["cands"], r["scores"])}
        for b in BONUSES:
            d[f"r4o_prior_{b:g}"] = pick(r["cands"], r["scores"], bonus=b)
        d["r4o_gate_prior_1"] = pick(r["cands"], r["scores"], bonus=1.0, gate=4)
        new[q] = d

    # grade only the pairs never graded before
    from langchain_core.messages import HumanMessage, SystemMessage
    import random

    def grade(q):
        have = judged.get(q, {})
        pool = {}
        for lst in new[q].values():
            for c in lst:
                if c["key"] not in have:
                    pool[c["key"]] = c
        if not pool:
            return q, {}
        keys = sorted(pool)
        random.Random(f"{q}-p2").shuffle(keys)
        body = "\n\n".join(f"C{i}: ({pool[k]['title']}) {pool[k]['text'][:700]}" for i, k in enumerate(keys, start=1))
        msgs = [SystemMessage(content=L.JUDGE_SYSTEM), HumanMessage(content=f"Question: {ALL[q]}\n\nPassages:\n{body}")]
        from judge import _call

        for attempt in range(3):
            try:
                data = json.loads(_call(msgs))["grades"]
                return q, {k: int(data.get(f"C{i}", 0)) for i, k in enumerate(keys, start=1)}
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    return q, {}
        return q, {}

    with ThreadPoolExecutor(workers) as ex:
        added = 0
        for q, g in ex.map(grade, list(new)):
            judged.setdefault(q, {}).update(g)
            added += len(g)
    L._save("judgments.json", judged)
    print(f"graded {added} new (query, chunk) pairs")

    qids = [q for q in ALL if q in judged and "_error" not in variants.get(q, {})]
    sets = {"baseline": lambda q: variants[q]["baseline"], "dense": lambda q: variants[q]["dense"],
            "rerank_hybrid (luna)": lambda q: variants[q]["rerank_hybrid"], "rerank_tiered (luna)": lambda q: variants[q]["rerank_tiered"]}
    for name in new[qids[0]]:
        sets[name] = (lambda n: (lambda q: new[q][n]))(name)
    rows = {n: {q: L.metrics_for(f(q), judged[q]) for q in qids} for n, f in sets.items()}

    def mean(n, key):
        return sum(rows[n][q][key] for q in qids) / len(qids)

    lines = ["# Retrieval lab, part 2: gpt-4o reranker and authority prior", "",
             f"{len(qids)} queries. Candidates: dense top-20. Reranker: {MODEL} (temperature 0). Judge: gpt-6.1-sol (blind to variant/tier). "
             f"gpt-4o rerank latency per query (20 candidates, 6 parallel workers): {sum(r['sec'] for r in cache.values())/len(cache):.1f}s", "",
             "| Variant | Precision@6 | Strict P@6 | nDCG@6 | MRR | Hit@6 | chunks | irrelevant/query | tier-1 share of chunks |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in sets:
        t1 = sum(rows[n][q]["t1"] for q in qids) / max(sum(rows[n][q]["n"] for q in qids), 1)
        lines.append(f"| {n} | {mean(n,'p'):.3f} | {mean(n,'ps'):.3f} | {mean(n,'ndcg'):.3f} | {mean(n,'mrr'):.3f} | {mean(n,'hit2'):.3f} | "
                     f"{mean(n,'n'):.1f} | {mean(n,'noise'):.2f} | {t1:.0%} |")
    lines += ["", "## Paired difference vs baseline (nDCG@6, 95% bootstrap CI)", "", "| Variant | d nDCG@6 | d Precision@6 |", "|---|---|---|"]
    for n in sets:
        if n == "baseline":
            continue
        a = L.boot_ci([rows[n][q]["ndcg"] - rows["baseline"][q]["ndcg"] for q in qids])
        b = L.boot_ci([rows[n][q]["p"] - rows["baseline"][q]["p"] for q in qids])
        lines.append(f"| {n} | {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}] | {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] |")
    (L.RESULTS / "lab_report_part2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
