"""ASHA-20 evaluation: 20 tests (23 runs incl. variants) through the real
router, graded by deterministic validators AND a gpt-6.1-sol judge, tracked
as a LangSmith experiment.

  python evaluation/asha20/run_asha20.py                  # full run -> LangSmith experiment
  python evaluation/asha20/run_asha20.py --only ASHA_008,ASHA_016B
  python evaluation/asha20/run_asha20.py --local          # no LangSmith dataset/experiment
  python evaluation/asha20/run_asha20.py --no-judge       # validators only (no judge cost)

A test case PASSES only if all three hold:
  1. no critical failure (from the validators or the judge),
  2. every hard deterministic check passed,
  3. weighted judge score >= PASS_THRESHOLD.
A high score never rescues a critical failure.

Real API calls, no mocks - same policy as the rest of evaluation/.
Writes report.json (one record per test, in the requested schema) and
summary.md next to this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.stdout.reconfigure(encoding="utf-8")

from harness import run_case  # noqa: E402  (also loads .env via src.generation.llm)
from judge import JUDGE_MODEL, WEIGHTS, judge  # noqa: E402
from validators import validate  # noqa: E402

from src.config import get_settings  # noqa: E402

PASS_THRESHOLD = 75.0
DATASET_PATH = HERE / "dataset.json"
CASES: dict[str, dict] = {c["test_id"]: c for c in json.loads(DATASET_PATH.read_text(encoding="utf-8"))}
RESULTS: dict[str, dict] = {}
USE_JUDGE = True


def target(inputs: dict) -> dict:
    """LangSmith target: one eval case in, one harness record out."""
    case = CASES[inputs["test_id"]]
    print(f"[{case['test_id']}] {case['name']}", flush=True)
    return run_case(case)


def grade(case: dict, record: dict) -> dict:
    validation = validate(case, record)
    judgement, judge_error = None, None
    if USE_JUDGE:
        try:
            judgement = judge(case, record)
        except Exception as exc:  # noqa: BLE001
            judge_error = f"{type(exc).__name__}: {exc}"

    score = judgement["weighted_score"] if judgement else None
    critical = sorted(set(validation["critical_failures"]) | set(judgement["failure_categories"] if judgement else []))
    reasons = []
    if critical:
        reasons.append("critical failure: " + ", ".join(critical))
    if validation["hard_failed"]:
        reasons.append("deterministic checks failed: " + ", ".join(validation["hard_failed"]))
    if USE_JUDGE and score is None:
        reasons.append(f"no judge score ({judge_error})")
    elif score is not None and score < PASS_THRESHOLD:
        reasons.append(f"weighted score {score} < {PASS_THRESHOLD}")

    return {
        "verdict": "FAIL" if reasons else "PASS",
        "fail_reasons": reasons,
        "weighted_score": score,
        "critical_failures": critical,
        # the pass rule is unchanged (score + critical + hard checks); this just
        # exposes cases where the judge's own verdict disagrees with the final one
        "judge_verdict_disagrees": bool(judgement and judgement.get("verdict") and judgement["verdict"] != ("FAIL" if reasons else "PASS")),
        "deterministic": validation,
        "judge": judgement,
        "judge_error": judge_error,
    }


def evaluator(run, example) -> dict:
    """LangSmith evaluator: logs every dimension / check as its own feedback key."""
    record = run.outputs or {}
    test_id = (example.inputs or {}).get("test_id")
    case = CASES[test_id]
    if "tool_trace" not in record:  # target itself crashed
        record = {"test_id": test_id, "user_query": case["turns"], "expected_behavior": case["expected_behavior"],
                  "failure_conditions": case["failure_conditions"], "asha_response": "", "retrieved_documents": [],
                  "source_metadata": [], "tool_trace": [], "turns": [], "error": str(run.error), "judge_score": None}
    result = grade(case, record)
    RESULTS[test_id] = {**record, "judge_score": result}

    j, d = result["judge"] or {}, result["deterministic"]
    fb = [
        {"key": "verdict_pass", "score": int(result["verdict"] == "PASS"), "comment": "; ".join(result["fail_reasons"])},
        {"key": "critical_failure", "score": int(bool(result["critical_failures"])), "comment": ", ".join(result["critical_failures"])},
        {"key": "deterministic_pass", "score": int(d["passed"]),
         "comment": "hard failed: " + ", ".join(d["hard_failed"]) + " | warnings: " + ", ".join(d["warnings"])},
    ]
    if result["weighted_score"] is not None:
        fb.append({"key": "weighted_score_100", "score": result["weighted_score"],
                   "comment": "; ".join(map(str, j.get("evidence_for_score", [])))[:1500]})
    for dim in WEIGHTS:
        if dim in j.get("applicable_dimensions", []):
            fb.append({"key": f"judge_{dim}", "score": j[dim] / 5})
    for metric in ("context_precision", "context_recall", "faithfulness", "answer_relevance", "precision_at_k"):
        if isinstance(j.get(metric), (int, float)):
            fb.append({"key": metric, "score": float(j[metric])})
    for c in d["checks"]:
        fb.append({"key": f"check_{c['name']}"[:180], "score": int(c["passed"]), "comment": f"[{c['severity']}] {c['detail']}"[:1000]})
    return {"results": fb}


def _ensure_dataset(client) -> str:
    """Dataset name carries a hash of dataset.json, so an edited dataset gets
    a new LangSmith dataset instead of mutating or deleting an old one."""
    digest = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()[:8]
    name = f"ashaa-eval-20-{digest}"
    if not client.has_dataset(dataset_name=name):
        ds = client.create_dataset(name, description="ASHAA 20-test evaluation suite (23 runs incl. variants).")
        client.create_examples(dataset_id=ds.id, examples=[
            {
                "inputs": {"test_id": c["test_id"], "turns": c["turns"], "attached_file": c.get("file")},
                "outputs": {"expected_behavior": c["expected_behavior"], "failure_conditions": c["failure_conditions"]},
                "metadata": {"test_id": c["test_id"], "category": c["category"], "name": c["name"]},
            }
            for c in CASES.values()
        ])
    return name


def _write_reports(ids: list[str], elapsed: float, experiment: str | None) -> None:
    records = [RESULTS[i] for i in ids if i in RESULTS]
    (HERE / "report.json").write_text(json.dumps(records, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    passed = [r for r in records if r["judge_score"]["verdict"] == "PASS"]
    scores = [r["judge_score"]["weighted_score"] for r in records if r["judge_score"]["weighted_score"] is not None]

    def avg(metric: str) -> str:
        vals = [r["judge_score"]["judge"][metric] for r in records
                if r["judge_score"]["judge"] and isinstance(r["judge_score"]["judge"].get(metric), (int, float))]
        return f"{sum(vals) / len(vals):.2f} (n={len(vals)})" if vals else "n/a"

    lines = [
        "# ASHA-20 evaluation summary", "",
        f"- Passed: **{len(passed)}/{len(records)}** (pass = no critical failure, all hard checks pass, score >= {PASS_THRESHOLD})",
        f"- Mean weighted score: {sum(scores) / len(scores):.1f}" if scores else "- Mean weighted score: n/a",
        f"- Judge: {JUDGE_MODEL} | ASHAA clinical model: {get_settings().llm.clinical_model} | elapsed {elapsed:.0f}s",
        f"- LangSmith experiment: {experiment}" if experiment else "- LangSmith: not uploaded (--local)",
        f"- Context precision {avg('context_precision')} | context recall {avg('context_recall')} | "
        f"faithfulness {avg('faithfulness')} | answer relevance {avg('answer_relevance')} | precision@K {avg('precision_at_k')}",
        "- Judge's own verdict disagrees with final verdict: " + (", ".join(r["test_id"] for r in records if r["judge_score"].get("judge_verdict_disagrees")) or "none"),
        "", "| Test | Verdict | Score | Critical failures | Hard checks failed | Warnings | Tiers retrieved |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in records:
        s, d = r["judge_score"], r["judge_score"]["deterministic"]
        lines.append(
            f"| {r['test_id']} {CASES[r['test_id']]['name']} | {s['verdict']} | {s['weighted_score']} | "
            f"{', '.join(s['critical_failures']) or '-'} | {', '.join(d['hard_failed']) or '-'} | "
            f"{', '.join(d['warnings']) or '-'} | {d['retrieval_tiers_turn1'] or '-'} |")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nFull records: {HERE / 'report.json'}")


def main() -> None:
    global USE_JUDGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated test ids")
    ap.add_argument("--local", action="store_true", help="skip LangSmith dataset/experiment")
    ap.add_argument("--no-judge", action="store_true", help="deterministic validators only")
    args = ap.parse_args()
    USE_JUDGE = not args.no_judge
    ids = [i.strip() for i in args.only.split(",")] if args.only else list(CASES)
    unknown = [i for i in ids if i not in CASES]
    if unknown:
        sys.exit(f"Unknown test ids: {unknown}")

    started = time.time()
    experiment = None
    if args.local:
        for i in ids:
            record = target({"test_id": i})
            RESULTS[i] = {**record, "judge_score": grade(CASES[i], record)}
    else:
        from langsmith import Client, evaluate

        client = Client()
        dataset = _ensure_dataset(client)
        examples = [e for e in client.list_examples(dataset_name=dataset) if e.inputs["test_id"] in ids]
        examples.sort(key=lambda e: ids.index(e.inputs["test_id"]))
        results = evaluate(
            target, data=examples, evaluators=[evaluator], experiment_prefix="asha20", max_concurrency=0,
            metadata={"judge_model": JUDGE_MODEL, "clinical_model": get_settings().llm.clinical_model,
                      "guard_model": get_settings().llm.guard_model, "top_k": get_settings().retrieval.top_k,
                      "score_threshold": get_settings().retrieval.score_threshold, "pass_threshold": PASS_THRESHOLD},
        )
        experiment = results.experiment_name
    _write_reports(ids, time.time() - started, experiment)


if __name__ == "__main__":
    main()
