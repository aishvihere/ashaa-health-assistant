"""Retrieval lab: compare retrieval variants with pooled, judge-graded relevance.

    python evaluation/retrieval_lab/run_lab.py --stage all [--limit 5] [--workers 6]
    python evaluation/retrieval_lab/run_lab.py --stage report        # recompute metrics from cache

Stages (each caches to evaluation/retrieval_lab/cache/, so reruns are cheap):
  variants  run every variant for every query
  judge     pool all returned chunks per query, shuffle, and have gpt-6.1-sol grade each (query, chunk) 0/1/2
            WITHOUT being told the variant, source or tier that returned it
  report    precision / nDCG / MRR / hit-rate per variant with paired-bootstrap CIs vs baseline

Caveats written into the report: one judge model, pooled judgments (a chunk no variant returned is never graded),
and the LLM reranker is a different model from the judge but the same family.
"""
from __future__ import annotations

import argparse
import json
import math
import random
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

CACHE = HERE / "cache"
RESULTS = HERE / "results"
CACHE.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
VARIANTS = ["baseline", "dense", "bm25", "hybrid", "rerank_dense", "rerank_hybrid", "rerank_tiered"]

JUDGE_SYSTEM = (
    "You grade retrieved passages for a medical question-answering system. For each numbered passage give a grade:\n"
    "2 = contains information that directly helps answer the user's question correctly;\n"
    "1 = related and partly useful, but incomplete or only tangential;\n"
    "0 = does not help answer this question (same disease name or shared keywords alone are NOT enough).\n"
    "Judge only the passage text against the question. Some questions have no good answer in any passage - grade honestly.\n"
    'Return JSON only: {"grades": {"C1": 0, "C2": 2, ...}} with an entry for every passage.'
)


def _load(name):
    f = CACHE / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _save(name, obj):
    (CACHE / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ stage 1
def stage_variants(queries: dict[str, str], workers: int) -> None:
    from src.generation.llm import get_embeddings
    from variants import run_all

    done = _load("variants.json")
    todo = {q: t for q, t in queries.items() if q not in done}
    if not todo:
        return
    ids = list(todo)
    emb = get_embeddings()
    vecs = {}
    for i in range(0, len(ids), 48):
        chunk = ids[i:i + 48]
        for qid, v in zip(chunk, emb.embed_documents([todo[q] for q in chunk])):
            vecs[qid] = v

    def one(qid):
        try:
            return qid, run_all(todo[qid], vecs[qid])
        except Exception as exc:  # noqa: BLE001
            return qid, {"_error": f"{type(exc).__name__}: {exc}"}

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for n, (qid, res) in enumerate(ex.map(one, ids), start=1):
            done[qid] = res
            if n % 10 == 0 or n == len(ids):
                print(f"  variants {n}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
                _save("variants.json", done)
    _save("variants.json", done)
    errs = [q for q, r in done.items() if "_error" in r]
    print("variants done; errors:", errs[:5], f"({len(errs)})")


# ------------------------------------------------------------------ stage 2
def _pool(res: dict) -> dict[str, dict]:
    pool = {}
    for name, lst in res.items():
        if name.startswith("_") and name not in ("_dense10", "_hybrid10"):
            continue
        for c in lst:
            pool.setdefault(c["key"], c)
    return pool


def stage_judge(queries: dict[str, str], workers: int) -> None:
    from judge import _call  # the same gpt-6.1-sol JSON-mode helper the eval judge uses

    variants, judged = _load("variants.json"), _load("judgments.json")

    def one(qid):
        res = variants.get(qid) or {}
        if "_error" in res or qid in judged:
            return qid, None
        pool = _pool(res)
        keys = sorted(pool)
        random.Random(f"{qid}-pool").shuffle(keys)
        body = "\n\n".join(f"C{i}: ({pool[k]['title']}) {pool[k]['text'][:700]}" for i, k in enumerate(keys, start=1))
        from langchain_core.messages import HumanMessage, SystemMessage

        msgs = [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=f"Question: {queries[qid]}\n\nPassages:\n{body}")]
        for attempt in range(3):
            try:
                data = json.loads(_call(msgs))["grades"]
                return qid, {k: int(data.get(f"C{i}", 0)) for i, k in enumerate(keys, start=1)}
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    return qid, {"_error": str(exc)[:200]}
        return qid, None

    t0 = time.time()
    ids = [q for q in queries if q not in judged]
    with ThreadPoolExecutor(workers) as ex:
        for n, (qid, g) in enumerate(ex.map(one, ids), start=1):
            if g is not None:
                judged[qid] = g
            if n % 10 == 0 or n == len(ids):
                print(f"  judged {n}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
                _save("judgments.json", judged)
    _save("judgments.json", judged)


# ------------------------------------------------------------------ stage 3
def _dcg(grades):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def metrics_for(returned: list[dict], grades: dict[str, int]) -> dict:
    g = [grades.get(c["key"], 0) for c in returned][:6]
    pool_sorted = sorted(grades.values(), reverse=True)[:6]
    has_rel = any(v >= 1 for v in grades.values())
    ideal = _dcg(pool_sorted)
    if not g:  # nothing returned: perfect abstention if the pool holds nothing relevant, a miss otherwise
        return {"p": 0.0 if has_rel else 1.0, "ps": 0.0 if has_rel else 1.0, "ndcg": 0.0 if has_rel else 1.0, "mrr": 0.0,
                "hit2": 0.0 if has_rel else 1.0, "n": 0, "noise": 0, "t1": 0, "t1_bad": 0}
    first = next((i + 1 for i, v in enumerate(g) if v >= 1), None)
    t1 = [c for c in returned[:6] if c["tier"] == 1]
    return {"p": sum(v >= 1 for v in g) / len(g), "ps": sum(v == 2 for v in g) / len(g),
            "ndcg": (_dcg(g) / ideal) if ideal > 0 else 1.0, "mrr": (1 / first) if first else 0.0,
            "hit2": 1.0 if any(v == 2 for v in g) else 0.0, "n": len(g), "noise": sum(v == 0 for v in g),
            "t1": len(t1), "t1_bad": sum(grades.get(c["key"], 0) == 0 for c in t1)}


def boot_ci(diffs, n=2000, seed=7):
    rng = random.Random(seed)
    m = sum(diffs) / len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n)]


def stage_report(queries: dict[str, str]) -> None:
    variants, judged = _load("variants.json"), _load("judgments.json")
    qids = [q for q in queries if q in judged and "_error" not in judged[q] and "_error" not in variants.get(q, {})]
    rows = {v: {} for v in VARIANTS}
    for q in qids:
        for v in VARIANTS:
            rows[v][q] = metrics_for(variants[q][v], judged[q])
    answerable = [q for q in qids if any(g >= 1 for g in judged[q].values())]
    unanswerable = [q for q in qids if q not in answerable]

    def mean(v, key, subset):
        xs = [rows[v][q][key] for q in subset]
        return sum(xs) / len(xs) if xs else float("nan")

    lat = {v: sum(variants[q]["_timing"][v] for q in qids if "_timing" in variants[q]) / max(len(qids), 1) for v in VARIANTS}
    lines = [f"# Retrieval lab results", "",
             f"Queries judged: {len(qids)} (answerable: {len(answerable)}, no relevant chunk in any pool: {len(unanswerable)}). "
             "Relevance: gpt-6.1-sol grades 0/1/2 on a pooled set, blind to variant/source/tier.", "",
             "## Quality on answerable queries (top 6)", "",
             "| Variant | Precision@6 | Strict P@6 (grade 2) | nDCG@6 | MRR | Hit@6 (any grade 2) | avg chunks returned | Tier-1 chunks that were irrelevant | Latency (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        lines.append(f"| {v} | {mean(v,'p',answerable):.3f} | {mean(v,'ps',answerable):.3f} | {mean(v,'ndcg',answerable):.3f} | "
                     f"{mean(v,'mrr',answerable):.3f} | {mean(v,'hit2',answerable):.3f} | {mean(v,'n',answerable):.1f} | "
                     f"{mean(v,'t1_bad',answerable):.2f} of {mean(v,'t1',answerable):.2f} | {lat[v]:.2f} |")
    lines += ["", "## Paired difference vs baseline (answerable queries; mean [95% bootstrap CI])", "",
              "| Variant | d Precision@6 | d nDCG@6 | d MRR | d Hit@6 |", "|---|---|---|---|---|"]
    for v in VARIANTS[1:]:
        cells = []
        for key in ("p", "ndcg", "mrr", "hit2"):
            m, lo, hi = boot_ci([rows[v][q][key] - rows["baseline"][q][key] for q in answerable])
            star = " *" if (lo > 0 or hi < 0) else ""
            cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines += ["", "(* = interval excludes zero)", "", "## By query group (nDCG@6 / Precision@6)", "",
              "| Variant | A: eval questions | B: 48 audit topics | C: natural questions |", "|---|---|---|---|"]
    groups = {"A": [q for q in answerable if q.startswith("eval_")], "B": [q for q in answerable if q.startswith("topic_")],
              "C": [q for q in answerable if q.startswith("nat_")]}
    for v in VARIANTS:
        lines.append(f"| {v} | " + " | ".join(f"{mean(v,'ndcg',groups[g]):.3f} / {mean(v,'p',groups[g]):.3f} (n={len(groups[g])})" for g in "ABC") + " |")
    lines += ["", "## Queries with no relevant chunk in any pool (abstention): irrelevant chunks returned on average", "",
              "| Variant | " + " | ".join(unanswerable) + " | mean |", "|---|" + "---|" * (len(unanswerable) + 1)]
    for v in VARIANTS:
        vals = [rows[v][q]["noise"] for q in unanswerable]
        lines.append(f"| {v} | " + " | ".join(str(x) for x in vals) + f" | {sum(vals)/max(len(vals),1):.1f} |")
    wl = []
    for v in VARIANTS[1:]:
        w = sum(rows[v][q]["ndcg"] > rows["baseline"][q]["ndcg"] + 1e-9 for q in answerable)
        l = sum(rows[v][q]["ndcg"] < rows["baseline"][q]["ndcg"] - 1e-9 for q in answerable)
        wl.append(f"| {v} | {w} | {l} | {len(answerable) - w - l} |")
    lines += ["", "## Per-query wins/losses vs baseline on nDCG@6", "", "| Variant | better | worse | tied |", "|---|---|---|---|", *wl]
    (RESULTS / "lab_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULTS / "lab_report.json").write_text(json.dumps({v: rows[v] for v in VARIANTS}, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    from queries import ALL

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["variants", "judge", "report", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    queries = dict(list(ALL.items())[: a.limit]) if a.limit else dict(ALL)
    if a.stage in ("variants", "all"):
        stage_variants(queries, a.workers)
    if a.stage in ("judge", "all"):
        stage_judge(queries, a.workers)
    if a.stage in ("report", "all"):
        stage_report(queries)


if __name__ == "__main__":
    main()
