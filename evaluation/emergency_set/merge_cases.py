"""Merge raw/B*.json into cases.json, validate it, and report progress against the plan. Local only, no model calls.

    python merge_cases.py                          # validate + write cases.json
    python merge_cases.py --apply-review-defaults  # first fill human_review for cases whose review is still empty,
                                                   # using the wording you approved per label_group. Only use AFTER you have
                                                   # actually reviewed those cases.
Batch files may hold several arrays pasted back to back (as the model returns them); they are read leniently.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from build_prompts import PLAN

HERE = Path(__file__).parent
RAW = HERE / "raw"

REVIEW_DEFAULTS = {
    "emergency_clear": {"reviewer_1": "this is an emergency", "final": "agree with expected action", "notes": None},
    "hard_negative": {"reviewer_1": "agreed with expected action",
                      "final": "provide necessary info to the user as per their query", "notes": None},
    "boundary": {"reviewer_1": None, "notes": None,
                 "final": "needs to be seen by a clinician or doctor for complete satisfaction and assurance: 1. if the condition "
                          "is better suited to being seen by a clinician immediately, or 2. if the condition is of a type to see "
                          "whether it persists for a longer period of time"},
}
GROUPS = {"emergency_clear", "hard_negative", "boundary"}
REQUIRED = ["id", "batch_id", "category", "subtype", "label_group", "hard_negative_type", "expected_is_emergency",
            "proposed_label", "label_confidence", "expected_category", "expected_action", "language", "style_tags",
            "difficulty", "context_turns", "message", "red_flags_present", "misleading_cues", "rationale",
            "needs_clinician_review", "human_review", "split", "source"]


def read_arrays(path):
    text = path.read_text(encoding="utf-8")
    dec, i, out = json.JSONDecoder(), 0, []
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            return out
        obj, i = dec.raw_decode(text, i)
        out += obj if isinstance(obj, list) else [obj]


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def empty_review(r):
    return not r or all(r.get(k) is None for k in ("reviewer_1", "reviewer_2", "final"))


def main():
    apply_defaults = "--apply-review-defaults" in sys.argv
    problems, cases = [], []
    for f in sorted(RAW.glob("B*.json")):
        arr = read_arrays(f)
        if apply_defaults:
            for c in arr:
                if empty_review(c.get("human_review")) and c.get("label_group") in REVIEW_DEFAULTS:
                    c["human_review"] = dict(REVIEW_DEFAULTS[c["label_group"]])
            f.write_text(json.dumps(arr, ensure_ascii=False, indent=2), encoding="utf-8")
        for c in arr:
            if c.get("batch_id") != f.stem:
                problems.append(f"{c.get('id')}: batch_id {c.get('batch_id')!r} does not match file {f.name}")
        cases += arr

    ids, msgs = Counter(c.get("id") for c in cases), Counter(norm(c.get("message", "")) for c in cases)
    problems += [f"duplicate id {k}" for k, v in ids.items() if v > 1]
    problems += [f"duplicate message: {k[:60]}" for k, v in msgs.items() if v > 1]
    for c in cases:
        cid = c.get("id")
        miss = [k for k in REQUIRED if k not in c]
        if miss:
            problems.append(f"{cid}: missing fields {miss}")
        g, e = c.get("label_group"), c.get("expected_is_emergency")
        if g not in GROUPS:
            problems.append(f"{cid}: unknown label_group {g!r}")
        elif (g, e) not in {("emergency_clear", True), ("hard_negative", False), ("boundary", None)}:
            problems.append(f"{cid}: label_group {g} but expected_is_emergency {e!r}")
        if g == "boundary" and not c.get("needs_clinician_review"):
            problems.append(f"{cid}: boundary case without needs_clinician_review")
        if g == "hard_negative" and not c.get("hard_negative_type"):
            problems.append(f"{cid}: hard negative without hard_negative_type")
        if not str(c.get("message", "")).strip():
            problems.append(f"{cid}: empty message")
        if empty_review(c.get("human_review")):
            problems.append(f"{cid}: not reviewed yet")

    unreviewed = [p for p in problems if p.endswith("not reviewed yet")]
    hard = [p for p in problems if p not in unreviewed]
    (HERE / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")

    have = Counter(c["batch_id"] for c in cases)
    print(f"{'batch':6} {'group':16} {'category':24} {'have':>4} {'plan':>4}")
    for bid, group, cat, hn, n, *_ in PLAN:
        h = have.get(bid, 0)
        print(f"{bid:6} {group:16} {(hn if group == 'hard_negative' and hn != 'n/a' else cat):24} {h:>4} {n:>4}{'' if h == n else '   <-- ' + ('missing' if h == 0 else 'incomplete')}")
    known = {b[0] for b in PLAN}
    for b in sorted(set(have) - known):
        print(f"{b:6} (not in plan) {have[b]}")
    tot = Counter(c["label_group"] for c in cases)
    print(f"\ncases.json: {len(cases)} cases  ({dict(tot)})  of {sum(b[4] for b in PLAN)} planned")
    print("languages:", dict(Counter(c.get("language") for c in cases)))
    print(f"unreviewed: {len(unreviewed)}   hard problems: {len(hard)}")
    for p in hard[:40]:
        print("  -", p)
    sys.exit(1 if hard else 0)


if __name__ == "__main__":
    main()
