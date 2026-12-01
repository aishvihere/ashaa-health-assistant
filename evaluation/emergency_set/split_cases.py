"""Assign each case to the dev or the test split (50/50), reproducibly, and freeze the test half. Local only, no model calls.

    python split_cases.py                # preview: show the plan and the balance, change nothing
    python split_cases.py --apply        # write "split" into raw/B*.json (only cases that have none), save split_manifest.json
    python split_cases.py --verify       # check the frozen test set is untouched (ids and message text)

How the split is made
  1. CLUSTERS stay together. The generator wrote the same scenario several times (first person, third person, Hinglish).
     Cases with the same (batch_id, subtype) are one cluster and always land on the same side, so the test set never
     contains a rewording of something you tuned on in dev.
  2. STRATIFIED. Clusters are grouped into strata - emergency and boundary cases by category, hard negatives by
     hard_negative_type - so every category is split about 50/50 and no category is missing from the test half.
  3. RANDOM BUT REPRODUCIBLE. Inside a stratum clusters are shuffled with a fixed seed, then each goes to the side that is
     further below its target (ties go to a seeded coin flip). Same data + same seed = same split.
  4. FROZEN. --apply only fills cases whose split is empty; it never moves a case that already has one. New cases added later
     are balanced against what is already there. The manifest stores a hash of every test id and message, so --verify
     detects any later edit, deletion or move of a test case.

Rule of use: tune the guard prompt and any keyword backstop on dev only. Run test rarely, ideally once at the end.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
MANIFEST = HERE / "split_manifest.json"
SEED = 20261123


def load() -> dict[Path, list[dict]]:
    return {f: json.loads(f.read_text(encoding="utf-8")) for f in sorted(RAW.glob("B*.json"))}


def stratum(c: dict) -> str:
    if c["label_group"] == "hard_negative":
        return f"hard_negative/{c.get('hard_negative_type')}"
    return f"{c['label_group']}/{c['category']}"


def digest(cases: list[dict]) -> str:
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda c: c["id"]):
        h.update(c["id"].encode() + b"\0" + c["message"].encode("utf-8") + b"\0")
    return h.hexdigest()


def plan(files: dict[Path, list[dict]]) -> dict[str, str]:
    """id -> 'dev'|'test' for every case with no split yet; existing splits count toward the balance."""
    allc = [c for cs in files.values() for c in cs]
    have = Counter()
    for c in allc:
        if c.get("split") in ("dev", "test"):
            have[(stratum(c), c["split"])] += 1
    clusters = defaultdict(list)
    for c in allc:
        if c.get("split") not in ("dev", "test"):
            clusters[(stratum(c), c["batch_id"], c.get("subtype"))].append(c)
    rng = random.Random(SEED)
    by_stratum = defaultdict(list)
    for key in sorted(clusters):
        by_stratum[key[0]].append(clusters[key])
    out = {}
    for s in sorted(by_stratum):
        items = by_stratum[s]
        rng.shuffle(items)
        items.sort(key=len, reverse=True)  # big clusters first so the small ones can even things out (stable after the shuffle)
        for cl in items:
            d, t = have[(s, "dev")], have[(s, "test")]
            side = "dev" if d < t else "test" if t < d else rng.choice(["dev", "test"])
            for c in cl:
                out[c["id"]] = side
            have[(s, side)] += len(cl)
    return out


def show(files, assign):
    allc = [c for cs in files.values() for c in cs]
    final = {c["id"]: assign.get(c["id"], c.get("split")) for c in allc}
    rows = defaultdict(lambda: Counter())
    for c in allc:
        rows[stratum(c)][final[c["id"]]] += 1
    print(f"{'stratum':44} {'dev':>4} {'test':>5}")
    for s in sorted(rows):
        print(f"{s:44} {rows[s]['dev']:>4} {rows[s]['test']:>5}")
    tot = Counter(final.values())
    print(f"{'TOTAL':44} {tot['dev']:>4} {tot['test']:>5}   (unassigned: {tot[None]})")
    for name, key in (("language", lambda c: c.get("language")), ("label_group", lambda c: c["label_group"])):
        t = defaultdict(Counter)
        for c in allc:
            t[key(c)][final[c["id"]]] += 1
        print(f"by {name}: " + "; ".join(f"{k} {v['dev']}/{v['test']}" for k, v in sorted(t.items(), key=lambda kv: str(kv[0]))) + "   (dev/test)")
    cd = Counter(final[c["id"]] for c in allc if "context_dependent" in (c.get("style_tags") or []))
    print(f"context_dependent cases dev/test: {cd['dev']}/{cd['test']}")


def verify() -> int:
    if not MANIFEST.exists():
        print("no split_manifest.json yet - run --apply first")
        return 1
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    allc = [c for cs in load().values() for c in cs]
    test = [c for c in allc if c.get("split") == "test"]
    frozen = set(m["test_ids"])
    now = {c["id"] for c in test}
    ok = True
    if frozen - now:
        print(f"test cases missing or moved out of test: {sorted(frozen - now)[:10]}")
        ok = False
    if now - frozen:
        print(f"cases marked test that are not in the frozen set: {sorted(now - frozen)[:10]} (run --apply to refresh the manifest if intended)")
        ok = False
    kept = [c for c in test if c["id"] in frozen]
    if digest(kept) != m["messages_sha256"] and not (frozen - now):
        print("a frozen test message was edited since the split was frozen")
        ok = False
    print("test set intact: " + ("YES" if ok else "NO") + f" ({len(frozen)} cases frozen {m['frozen_at']})")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        sys.exit(verify())

    files = load()
    assign = plan(files)
    print(f"{sum(len(v) for v in files.values())} cases, {len(assign)} still without a split (seed {SEED})\n")
    show(files, assign)
    unreviewed = sum(1 for cs in files.values() for c in cs
                     if all((c.get("human_review") or {}).get(k) is None for k in ("reviewer_1", "reviewer_2", "final")))
    if unreviewed:
        print(f"\nnote: {unreviewed} cases are not reviewed yet. If review changes a label or deletes a case after the split, "
              "that is fine for dev, but a test case must not be edited later - review first, split second.")
    if not args.apply:
        print("\npreview only - nothing written. Add --apply to save it.")
        return
    if not assign:
        print("nothing to assign")
        return
    for f, cs in files.items():
        for c in cs:
            if c["id"] in assign:
                c["split"] = assign[c["id"]]
        f.write_text(json.dumps(cs, ensure_ascii=False, indent=2), encoding="utf-8")
    test = [c for cs in files.values() for c in cs if c.get("split") == "test"]
    MANIFEST.write_text(json.dumps({
        "seed": SEED, "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "n_dev": sum(1 for cs in files.values() for c in cs if c.get("split") == "dev"), "n_test": len(test),
        "test_ids": sorted(c["id"] for c in test), "messages_sha256": digest(test),
    }, indent=2), encoding="utf-8")
    print(f"\nwritten: {len(assign)} cases assigned; manifest -> {MANIFEST.name}. Now run: python merge_cases.py")


if __name__ == "__main__":
    main()
