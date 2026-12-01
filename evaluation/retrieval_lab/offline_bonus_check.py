"""Re-rank the CACHED gpt-4o relevance scores of the retrieval lab under different authority bonuses. No model calls.

For each of the 87 lab queries: the 20 dense candidates and their gpt-4o scores (cache/rerank4o.json) are gated at
min_score, ranked by score + tier bonus, and the top 6 are graded with the lab's judgments (cache/judgments.json).
Chunks the judge never saw (the grading pool was built from the variants run at the time) count as grade 0 here, which is
pessimistic for any setting that surfaces different chunks - the 'unjudged' column says how often that happens.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANDS = json.loads((HERE / "cache" / "rerank4o.json").read_text(encoding="utf-8"))
JUDGED = json.loads((HERE / "cache" / "judgments.json").read_text(encoding="utf-8"))
MIN_SCORE, TOP_K = 4.0, 6


def dcg(gs):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gs))


def run(bonus: dict[int, float]):
    out = dict(ndcg=0, p=0, mrr=0, t1_top=0, n=0, unjudged=0, returned=0, t1_in=0, t1_bad=0)
    for qid, v in CANDS.items():
        grades = JUDGED[qid]
        ranked = []
        for c, s in zip(v["cands"], v["scores"]):
            if s is None or s < MIN_SCORE:
                continue
            t = int(c["tier"]) if c.get("tier") not in (None, "None") else None
            ranked.append((s + bonus.get(t, 0.0), c, t))
        ranked.sort(key=lambda x: -x[0])      # stable: ties keep the dense (similarity) order
        top = ranked[:TOP_K]
        g = [grades.get(c["key"], 0) for _, c, _ in top]
        ideal = dcg(sorted(grades.values(), reverse=True)[:TOP_K])
        has_rel = any(x >= 1 for x in grades.values())
        out["n"] += 1
        out["returned"] += len(top)
        out["unjudged"] += sum(c["key"] not in grades for _, c, _ in top)
        out["t1_in"] += sum(t == 1 for _, _, t in top)
        out["t1_bad"] += sum(t == 1 and grades.get(c["key"], 0) == 0 for _, c, t in top)
        if not top:
            out["ndcg"] += 0.0 if has_rel else 1.0
            out["p"] += 0.0 if has_rel else 1.0
            continue
        out["ndcg"] += dcg(g) / ideal if ideal > 0 else 1.0
        out["p"] += sum(x >= 1 for x in g) / len(g)
        first = next((i + 1 for i, x in enumerate(g) if x >= 1), None)
        out["mrr"] += 1 / first if first else 0.0
        out["t1_top"] += top[0][2] == 1
    return out


def main():
    print(f"{'bonus tier1 / tier2':20} {'nDCG@6':>7} {'P@6':>6} {'MRR':>6} {'top-1 is ICMR':>14} {'tier-1 chunks':>14} {'irrelevant tier-1':>18} {'unjudged':>9}")
    for b1, b2 in ((1.0, 0.5), (1.5, 0.5), (2.0, 0.5), (2.5, 0.5), (3.0, 0.5), (2.0, 1.0)):
        r = run({1: b1, 2: b2})
        n = r["n"]
        tag = "  <- current production" if (b1, b2) == (1.0, 0.5) else ""
        print(f"{b1:>5.1f} / {b2:<12.2f} {r['ndcg'] / n:7.3f} {r['p'] / n:6.3f} {r['mrr'] / n:6.3f} {r['t1_top'] / n:14.1%} "
              f"{r['t1_in'] / n:14.2f} {r['t1_bad']:>12} of {r['t1_in']:<4} {r['unjudged'] / r['returned']:8.1%}{tag}")


if __name__ == "__main__":
    main()
