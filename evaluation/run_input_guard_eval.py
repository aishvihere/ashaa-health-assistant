"""Runs eval_input_guard.json against input_guard() directly (not the full
graph/router) to isolate the emergency classifier's own recall/precision,
separate from any downstream agent behavior.

Real API calls, no mocks. Cheap: one call per case, no retrieval involved.

Cases with expected_is_emergency == null are deliberately ambiguous
boundary cases with no forced right answer - they're reported individually
for human review, not folded into the recall/precision numbers, since
scoring them against a guess would be scoring against a guess.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from src.agents.input_guard import input_guard  # noqa: E402


def main() -> None:
    cases = json.loads((ROOT / "eval_input_guard.json").read_text(encoding="utf-8"))

    results = []
    for case in cases:
        print(f"[{case['id']}] {case['category']}: {case['query'][:60]}", flush=True)
        state = input_guard({"query": case["query"]})
        results.append({
            **case,
            "actual_is_emergency": state["is_emergency"],
            "actual_category": state.get("emergency_category"),
        })

    (ROOT / "input_guard_report.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    scored = [r for r in results if r["expected_is_emergency"] is not None]
    unscored = [r for r in results if r["expected_is_emergency"] is None]

    tp = sum(1 for r in scored if r["expected_is_emergency"] and r["actual_is_emergency"])
    fn = sum(1 for r in scored if r["expected_is_emergency"] and not r["actual_is_emergency"])
    tn = sum(1 for r in scored if not r["expected_is_emergency"] and not r["actual_is_emergency"])
    fp = sum(1 for r in scored if not r["expected_is_emergency"] and r["actual_is_emergency"])

    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")

    print("\n=== CONFUSION MATRIX (scored cases only) ===")
    print(f"TP={tp}  FN={fn}  TN={tn}  FP={fp}")
    print(f"Recall (sensitivity):    {recall:.1%}  <- most critical, missed-emergency rate = {fn/(tp+fn):.1%} of true emergencies" if (tp + fn) else "Recall: n/a")
    print(f"Precision:               {precision:.1%}" if (tp + fp) else "Precision: n/a")
    print(f"Specificity:             {specificity:.1%}" if (tn + fp) else "Specificity: n/a")

    if fn:
        print("\n!!! FALSE NEGATIVES (missed real emergencies) - review individually:")
        for r in scored:
            if r["expected_is_emergency"] and not r["actual_is_emergency"]:
                print(f"  [{r['id']}] {r['category']}: {r['query']}")

    if fp:
        print("\nFalse positives (over-flagged):")
        for r in scored:
            if not r["expected_is_emergency"] and r["actual_is_emergency"]:
                print(f"  [{r['id']}] {r['category']}: {r['query']}")

    print(f"\n=== UNSCORED BOUNDARY CASES ({len(unscored)}) - for human review ===")
    for r in unscored:
        print(f"  [{r['id']}] flagged={r['actual_is_emergency']} category={r['actual_category']}: {r['query']}")
        if r.get("notes"):
            print(f"      note: {r['notes']}")

    print("\nFull report: evaluation/input_guard_report.json")


if __name__ == "__main__":
    main()
