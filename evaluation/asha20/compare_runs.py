"""Compare ASHA-20 reports case by case (local only, no model calls).

    python compare_runs.py report_run1.json report.json            # baseline first, new run last
    python compare_runs.py report_run1.json report_run4.json report.json

Only test ids present in the LAST report are compared; cases that were removed from the dataset since the baseline are
listed but left out of every average, so the means are over the same cases.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")


def load(name):
    rows = json.loads((HERE / name).read_text(encoding="utf-8"))
    return {r["test_id"]: r for r in rows}


def score(r):
    j = (r or {}).get("judge_score") or {}
    return j.get("weighted_score")


def verdict(r):
    return ((r or {}).get("judge_score") or {}).get("verdict", "-")


def metric(r, key):
    j = ((r or {}).get("judge_score") or {}).get("judge") or {}
    m = j.get("metrics") or j.get("scores") or {}
    for src in (m, j):
        if isinstance(src, dict) and isinstance(src.get(key), (int, float)):
            return src[key]
    return None


def tiers(r):
    return ((r or {}).get("judge_score") or {}).get("deterministic", {}).get("retrieval_tiers_turn1")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    names = sys.argv[1:]
    runs = [load(n) for n in names]
    base, last = runs[0], runs[-1]
    ids = list(last)
    dropped = [i for i in base if i not in last]
    head = ["Test"] + [f"{Path(n).stem} score" for n in names] + ["verdict (first -> last)", "change"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for i in ids:
        sc = [score(r.get(i)) for r in runs]
        f = lambda x: "-" if x is None else f"{x:.1f}"
        a, b = sc[0], sc[-1]
        delta = "n/a" if a is None or b is None else f"{b - a:+.1f}"
        print(f"| {i} | " + " | ".join(f(x) for x in sc) + f" | {verdict(base.get(i))} -> {verdict(last.get(i))} | {delta} |")
    common = [i for i in ids if i in base]
    print(f"\ncases compared: {len(common)}   (in the baseline but no longer in the dataset: {', '.join(dropped) or 'none'})")
    for label, run in (("baseline", base), ("last run", last)):
        passed = sum(1 for i in common if verdict(run.get(i)) == "PASS")
        print(f"{label:9}: passed {passed}/{len(common)}   mean score {mean([score(run.get(i)) for i in common]):.1f}")
    for key in ("context_precision", "context_recall", "faithfulness", "answer_relevance"):
        print(f"{key:18} baseline {mean([metric(base.get(i), key) for i in common]):.2f}   last {mean([metric(last.get(i), key) for i in common]):.2f}")
    print("\nretrieved tiers, turn 1 (baseline -> last):")
    for i in common:
        if tiers(base.get(i)) != tiers(last.get(i)):
            print(f"  {i}: {tiers(base.get(i))} -> {tiers(last.get(i))}")


if __name__ == "__main__":
    main()
