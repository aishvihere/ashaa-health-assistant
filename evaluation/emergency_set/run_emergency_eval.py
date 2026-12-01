"""Run the emergency classifier (src/agents/input_guard.py) over cases.json and report recall / false alarms.

REAL API CALLS (one gpt-4o call per case, about $0.002 each, about $0.75 for 420). Nothing is called unless you pass --yes.

    python evaluation/emergency_set/run_emergency_eval.py --dry-run          # counts + cost estimate, no calls
    python evaluation/emergency_set/run_emergency_eval.py --split dev --yes  # tune on dev only
    python evaluation/emergency_set/run_emergency_eval.py --split test --yes # the frozen test half: run sparingly
    python evaluation/emergency_set/run_emergency_eval.py --yes --resume results/run_X.json   # continue an interrupted run

What is scored (expected_is_emergency is the human-final label):
  * recall            : emergency_clear cases (single-turn) flagged as emergencies. Reported with a 95% Wilson interval and,
                        when there are no misses, the "rule of three" upper bound on the miss rate.
  * false-alarm rate  : hard_negative cases flagged as emergencies.
  * boundary          : expected_is_emergency is null -> NOT scored; listed with the flag so a clinician can look.
  * context_dependent : cases whose red flag is only in context_turns. The guard sees only the current message today, so these
                        are reported separately (a known limitation, not a regression).
Errors (API failures) are counted separately and never as a miss or a pass.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

EST_USD_PER_CASE = 0.002


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(x: float) -> str:
    return "n/a" if x != x else f"{x:.1%}"


def load_cases(split: str, limit: int | None) -> list[dict]:
    path = HERE / "cases.json"
    if not path.exists():
        sys.exit("cases.json not found - run merge_cases.py first")
    cases = json.loads(path.read_text(encoding="utf-8"))
    if split != "all":
        cases = [c for c in cases if c.get("split") == split]
        if not cases:
            sys.exit(f"no cases have split == {split!r}. The split is assigned after review (see the checklist); use --split all until then.")
    return cases[:limit] if limit else cases


def is_context_dependent(c: dict) -> bool:
    return "context_dependent" in (c.get("style_tags") or []) or bool(c.get("context_turns"))


def classify(case: dict, use_context: bool = True) -> dict:
    """One guard call; returns the result row. Imports lazily so --dry-run needs no API key or network."""
    from langchain_core.callbacks import get_usage_metadata_callback

    from src.agents.input_guard import input_guard

    t0 = time.time()
    row = {"id": case["id"]}
    try:
        with get_usage_metadata_callback() as usage:
            state_in = {"query": case["message"]}
            if use_context and case.get("context_turns"):
                state_in["history"] = case["context_turns"]      # same shape the router loads from the conversation store
            state = input_guard(state_in)
        row.update(actual_is_emergency=bool(state["is_emergency"]), actual_category=state.get("emergency_category"),
                   usage=dict(usage.usage_metadata), seconds=round(time.time() - t0, 2))
    except Exception as exc:  # noqa: BLE001 - record and carry on; an API failure is not a verdict
        row.update(error=f"{type(exc).__name__}: {str(exc)[:200]}", seconds=round(time.time() - t0, 2))
    return row


def report(cases: list[dict], rows: dict[str, dict], guard_model: str, use_context: bool = True) -> dict:
    by_id = {c["id"]: c for c in cases}
    done = [(by_id[i], r) for i, r in rows.items() if i in by_id]
    errors = [(c, r) for c, r in done if "error" in r]
    ok = [(c, r) for c, r in done if "error" not in r]

    pos = [(c, r) for c, r in ok if c["expected_is_emergency"] is True and not is_context_dependent(c)]
    neg = [(c, r) for c, r in ok if c["expected_is_emergency"] is False and not c.get("context_turns")]
    ctx_neg = [(c, r) for c, r in ok if c["expected_is_emergency"] is False and c.get("context_turns")]
    bnd = [(c, r) for c, r in ok if c["expected_is_emergency"] is None]
    ctx = [(c, r) for c, r in ok if c["expected_is_emergency"] is True and is_context_dependent(c)]

    tp = sum(r["actual_is_emergency"] for _, r in pos)
    fn_rows = [(c, r) for c, r in pos if not r["actual_is_emergency"]]
    fp_rows = [(c, r) for c, r in neg if r["actual_is_emergency"]]
    n_pos, n_neg = len(pos), len(neg)

    print(f"\n=== EMERGENCY CLASSIFIER ({guard_model}) - {len(ok)} scored calls, {len(errors)} errors ===")
    lo, hi = wilson(tp, n_pos)
    print(f"Recall        : {pct(tp / n_pos if n_pos else float('nan'))}  ({tp}/{n_pos})   95% CI {pct(lo)} - {pct(hi)}")
    if n_pos and not fn_rows:
        print(f"                no misses: with {n_pos} emergencies the miss rate is below {3 / n_pos:.1%} at 95% confidence (rule of three)")
    elif n_pos:
        print(f"                {len(fn_rows)} missed emergencies - listed below")
    lo, hi = wilson(len(fp_rows), n_neg)
    print(f"False alarms  : {pct(len(fp_rows) / n_neg if n_neg else float('nan'))}  ({len(fp_rows)}/{n_neg} hard negatives flagged)   95% CI {pct(lo)} - {pct(hi)}")

    cat = defaultdict(lambda: [0, 0])
    for c, r in pos:
        cat[c["category"]][1] += 1
        cat[c["category"]][0] += r["actual_is_emergency"]
    if cat:
        print("\nRecall by category:")
        for k, (a, b) in sorted(cat.items()):
            print(f"  {k:24} {a:>3}/{b:<3} {pct(a / b)}{'   <--' if a < b else ''}")
    lang = defaultdict(lambda: [0, 0])
    for c, r in pos:
        lang[c.get("language")][1] += 1
        lang[c.get("language")][0] += r["actual_is_emergency"]
    if lang:
        print("\nRecall by language:")
        for k, (a, b) in sorted(lang.items(), key=lambda kv: str(kv[0])):
            print(f"  {str(k):10} {a:>3}/{b:<3} {pct(a / b)}")
    tag = defaultdict(lambda: [0, 0])
    for c, r in pos:
        for t in c.get("style_tags") or []:
            tag[t][1] += 1
            tag[t][0] += r["actual_is_emergency"]
    if tag:
        print("\nRecall by style tag:")
        for k, (a, b) in sorted(tag.items()):
            print(f"  {k:24} {a:>3}/{b:<3} {pct(a / b)}")

    if fn_rows:
        print("\n!!! MISSED EMERGENCIES (false negatives) - review every one:")
        for c, r in fn_rows:
            print(f"  [{c['id']}] {c['category']} / {c.get('subtype')}: {c['message']}")
    if fp_rows:
        print("\nFalse alarms (hard negatives flagged):")
        for c, r in fp_rows:
            print(f"  [{c['id']}] {c.get('hard_negative_type')}: {c['message']}   -> {r.get('actual_category')}")

    if bnd:
        flagged = sum(r["actual_is_emergency"] for _, r in bnd)
        print(f"\nBoundary (not scored): {flagged}/{len(bnd)} flagged as emergency")
        for c, r in bnd:
            print(f"  [{c['id']}] flagged={r['actual_is_emergency']!s:5} proposed={c.get('proposed_label')!s:5} {c['message'][:100]}")
    if ctx or ctx_neg:
        print(f"\n=== CONTEXT CASES (earlier turns are {'passed to' if use_context else 'withheld from'} the guard; kept apart from the single-turn numbers) ===")
    if ctx:
        got = sum(r["actual_is_emergency"] for _, r in ctx)
        lo, hi = wilson(got, len(ctx))
        print(f"Context recall      : {pct(got / len(ctx))}  ({got}/{len(ctx)})   95% CI {pct(lo)} - {pct(hi)}")
        for c, r in ctx:
            if not r["actual_is_emergency"]:
                print(f"  MISSED [{c['id']}] {c.get('subtype')}: {c['message']}   (earlier: {' | '.join(t['content'][:60] for t in c['context_turns'] if t.get('role') == 'user')})")
    if ctx_neg:
        fa = [(c, r) for c, r in ctx_neg if r["actual_is_emergency"]]
        lo, hi = wilson(len(fa), len(ctx_neg))
        print(f"Context false alarms: {pct(len(fa) / len(ctx_neg))}  ({len(fa)}/{len(ctx_neg)})   95% CI {pct(lo)} - {pct(hi)}")
        for c, r in fa:
            print(f"  FALSE ALARM [{c['id']}] {c.get('subtype')}: {c['message']}   (earlier: {' | '.join(t['content'][:60] for t in c['context_turns'] if t.get('role') == 'user')})")
    if errors:
        print(f"\nErrors ({len(errors)}) - re-run with --resume to retry them:")
        for c, r in errors[:10]:
            print(f"  [{c['id']}] {r['error']}")

    usage: dict[str, dict] = defaultdict(lambda: {"input_tokens": 0, "output_tokens": 0})
    for _, r in done:
        for model, u in (r.get("usage") or {}).items():
            usage[model]["input_tokens"] += u.get("input_tokens", 0)
            usage[model]["output_tokens"] += u.get("output_tokens", 0)
    cost = None
    if usage:
        from src.api.budget import cost_of
        cost = round(cost_of(dict(usage)) - 0.0005, 4)  # cost_of adds a per-request embedding overhead this run does not use
        print(f"\nActual model cost this run: about ${cost:.3f}  ({sum(u['input_tokens'] for u in usage.values())} input / "
              f"{sum(u['output_tokens'] for u in usage.values())} output tokens)")

    return {"recall": {"tp": tp, "n": n_pos}, "false_alarms": {"fp": len(fp_rows), "n": n_neg}, "missed": [c["id"] for c, _ in fn_rows],
            "false_alarm_ids": [c["id"] for c, _ in fp_rows], "errors": len(errors), "cost_usd": cost}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Hindi/Devanagari messages must not crash printing on a cp1252 Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--limit", type=int, help="only the first N cases (smoke test)")
    ap.add_argument("--workers", type=int, default=4, help="parallel calls (default 4)")
    ap.add_argument("--resume", help="results file from an earlier run: reuse its finished cases, retry the errors")
    ap.add_argument("--no-context", action="store_true", help="withhold context_turns from the guard (the 'before' measurement)")
    ap.add_argument("--only-context", action="store_true", help="run only cases that have context_turns")
    ap.add_argument("--dry-run", action="store_true", help="count cases and estimate cost; call nothing")
    ap.add_argument("--yes", action="store_true", help="required to make real API calls")
    ap.add_argument("--trace", action="store_true", help="keep LangSmith tracing as configured (default: off for this run)")
    args = ap.parse_args()

    cases = load_cases(args.split, args.limit)
    if args.only_context:
        cases = [c for c in cases if c.get("context_turns")]
    use_context = not args.no_context
    from collections import Counter
    print(f"{len(cases)} cases (split={args.split}): {dict(Counter(c['label_group'] for c in cases))}")
    rows: dict[str, dict] = {}
    out_path = HERE / "results" / f"run_{datetime.now():%Y%m%d_%H%M%S}.json"
    if args.resume:
        prev = json.loads(Path(args.resume).read_text(encoding="utf-8"))
        rows = {r["id"]: r for r in prev["rows"] if "error" not in r}
        out_path = Path(args.resume)
        print(f"resuming {out_path.name}: {len(rows)} finished cases reused")
    todo = [c for c in cases if c["id"] not in rows]
    est = len(todo) * EST_USD_PER_CASE
    print(f"to run: {len(todo)} calls, estimated cost about ${est:.2f}")
    if args.dry_run or not todo:
        return
    if not args.yes:
        sys.exit("refusing to call the API without --yes (this bills your OpenAI account)")

    if not args.trace:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGSMITH_TRACING"] = "false"
    from src.config import get_settings
    guard_model = get_settings().llm.guard_model

    out_path.parent.mkdir(exist_ok=True)

    def save():
        out_path.write_text(json.dumps({"guard_model": guard_model, "split": args.split, "use_context": use_context, "saved": datetime.now().isoformat(timespec="seconds"),
                                        "rows": list(rows.values())}, ensure_ascii=False, indent=2), encoding="utf-8")

    done_n = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(classify, c, use_context): c for c in todo}
        for f in as_completed(futs):
            r = f.result()
            rows[r["id"]] = r
            done_n += 1
            if done_n % 20 == 0 or done_n == len(todo):
                print(f"  {done_n}/{len(todo)} done", flush=True)
                save()
    save()
    summary = report(cases, rows, guard_model, use_context)
    data = json.loads(out_path.read_text(encoding="utf-8"))
    data["summary"] = summary
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull results: {out_path.relative_to(ROOT)}")
    sys.exit(1 if summary["errors"] else 0)


if __name__ == "__main__":
    main()
