"""Generate the remaining emergency-set batches through the OpenAI API (REAL CALLS - bills your account).

Nothing is called unless you pass --yes. Local-only preview first:

    python evaluation/emergency_set/generate_batches.py --dry-run
    python evaluation/emergency_set/generate_batches.py --batches B02 B03 --yes     # a couple of batches first
    python evaluation/emergency_set/generate_batches.py --yes                      # every missing batch
    python evaluation/emergency_set/generate_batches.py --model gpt-4o --yes       # stronger (and ~15x dearer) generator

How it works (one call per batch, run one after another so each AVOID list sees the earlier output):
  * system prompt  = prompts/_system.md (from generation_prompt.md);  user prompt = build_prompts.build(batch), rebuilt right
    before the call from everything already saved in raw/;
  * the reply is parsed (a markdown fence is tolerated), checked, and saved to raw/<batch>.json only if it is valid;
  * a bad reply is retried once with the problems listed; if still bad it goes to raw/_failed/<batch>.txt for you to look at;
  * duplicates of existing messages are dropped (and reported), so a batch can come back a few cases short;
  * human_review stays empty - labels are still yours to review. Afterwards: python merge_cases.py

The generator model is NOT the classifier under test (gpt-4o): a model grading its own writing flatters itself.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from build_prompts import B, E, H, PLAN, build, load_system_prompt  # noqa: E402
from merge_cases import REQUIRED, norm, read_arrays  # noqa: E402

RAW = HERE / "raw"

# USD per 1M tokens (input, output). Edit if rates differ; unknown models use the project default in src/api/budget.py.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00), "gpt-6.1-sol": (2.00, 10.00)}
OUT_TOKENS_PER_CASE = 450  # the JSON schema is verbose; measured by eye on the first batches (about 350-450)
TEMPERATURE_OK = ("gpt-4o",)  # newer models reject non-default temperature; leave it unset for those


def price(model: str) -> tuple[float, float]:
    for k in sorted(PRICES, key=len, reverse=True):
        if model.startswith(k):
            return PRICES[k]
    from src.api.budget import DEFAULT_PRICE
    return DEFAULT_PRICE


def estimate(batches, system_chars: int, model: str) -> tuple[float, int, int]:
    p_in, p_out = price(model)
    t_in = sum((system_chars + len(build(b))) / 4 for b in batches)
    t_out = sum(b[4] * OUT_TOKENS_PER_CASE for b in batches)
    return t_in / 1e6 * p_in + t_out / 1e6 * p_out, int(t_in), int(t_out)


def parse_array(text: str) -> list[dict]:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    start, end = t.find("["), t.rfind("]")
    if start < 0 or end < 0:
        raise ValueError("no JSON array found in the reply")
    out = json.loads(t[start:end + 1])
    if not isinstance(out, list) or not all(isinstance(x, dict) for x in out):
        raise ValueError("reply is not an array of objects")
    return out


def existing_messages() -> set[str]:
    msgs = set()
    for f in RAW.glob("B*.json"):
        msgs |= {norm(c.get("message", "")) for c in read_arrays(f)}
    return msgs


def check(cases: list[dict], batch) -> list[str]:
    bid, group, cat, hn, n, *_ = batch
    probs = []
    if len(cases) != n:
        probs.append(f"expected {n} cases, got {len(cases)}")
    for i, c in enumerate(cases, 1):
        miss = [k for k in REQUIRED if k not in c]
        if miss:
            probs.append(f"case {i}: missing fields {miss}")
            continue
        want = {E: True, H: False, B: None}[group]
        if c["label_group"] != group:
            probs.append(f"case {i}: label_group {c['label_group']!r}, expected {group!r}")
        if c["expected_is_emergency"] is not want:
            probs.append(f"case {i}: expected_is_emergency {c['expected_is_emergency']!r}, must be {want!r} for {group}")
        if group == B and c.get("needs_clinician_review") is not True:
            probs.append(f"case {i}: boundary case needs needs_clinician_review = true")
        if group == H and not c.get("hard_negative_type"):
            probs.append(f"case {i}: hard negative without hard_negative_type")
        if bid.startswith("B23"):
            turns = c.get("context_turns")
            if not (isinstance(turns, list) and turns and all(isinstance(t, dict) and t.get("role") in ("user", "assistant")
                                                              and str(t.get("content", "")).strip() for t in turns)):
                probs.append(f"case {i}: context_turns must be a non-empty list of {{role, content}} turns")
            elif not any(t["role"] == "user" for t in turns):
                probs.append(f"case {i}: context_turns has no user turn")
            if "context_dependent" not in (c.get("style_tags") or []):
                probs.append(f"case {i}: missing the context_dependent tag")
        if group == E and not cat.startswith("context") and c["category"] != cat:
            probs.append(f"case {i}: category {c['category']!r}, expected {cat!r}")
        if not str(c["message"]).strip():
            probs.append(f"case {i}: empty message")
    return probs[:12]


def _clean_context(cases: list[dict], batch) -> None:
    """B23 only: the model sometimes copies the final message into context_turns; drop that trailing duplicate, and map
    language / category values the schema does not allow."""
    if not batch[0].startswith("B23"):
        return
    lang = {"ta": "other", "tamil": "other", "hi": "hi-deva", "bn": "other", "mr": "other", "te": "other"}
    for c in cases:
        turns = c.get("context_turns") or []
        while turns and turns[-1].get("role") == "user" and norm(str(turns[-1].get("content", ""))) == norm(str(c.get("message", ""))):
            turns.pop()
        c["context_turns"] = turns
        c["language"] = lang.get(str(c.get("language")).lower(), c.get("language"))
        if c.get("category") == "mental_health_crisis":
            c["category"] = "suicide_self_harm"


def finalise(cases: list[dict], batch) -> list[dict]:
    """Normalise ids / batch_id / review fields; drop messages already used anywhere in raw/."""
    bid = batch[0]
    _clean_context(cases, batch)
    seen, kept, dropped = existing_messages(), [], 0
    for c in cases:
        m = norm(str(c.get("message", "")))
        if m in seen:
            dropped += 1
            continue
        seen.add(m)
        kept.append(c)
    for i, c in enumerate(kept, 1):
        c["id"] = f"EM-{bid}-{i:03d}"
        c["batch_id"] = bid
        c["human_review"] = {"reviewer_1": None, "reviewer_2": None, "final": None, "notes": None}
        c["split"] = None
        c["source"] = "synthetic_llm"
    if dropped:
        print(f"    dropped {dropped} duplicate message(s)")
    return kept


def call_model(llm, system: str, user: str, extra: str | None = None):
    from langchain_core.messages import HumanMessage, SystemMessage
    msgs = [SystemMessage(content=system), HumanMessage(content=user + (f"\n\nYour previous reply was rejected: {extra}\nReturn the corrected, complete JSON array only." if extra else ""))]
    return llm.invoke(msgs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", nargs="*", help="only these batch ids (default: every batch with no raw/<id>.json)")
    ap.add_argument("--model", default="gpt-4o-mini", help="generator model (default gpt-4o-mini; must differ from the gpt-4o classifier)")
    ap.add_argument("--max-usd", type=float, default=1.0, help="stop when the running cost passes this (default $1)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="required to make real API calls")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")

    RAW.mkdir(exist_ok=True)
    have = {f.stem for f in RAW.glob("B*.json")}
    todo = [b for b in PLAN if (b[0] in args.batches if args.batches else b[0] not in have)]
    unknown = set(args.batches or []) - {b[0] for b in PLAN}
    if unknown:
        sys.exit(f"unknown batch ids: {sorted(unknown)}")
    overwrite = [b[0] for b in todo if b[0] in have]
    if overwrite:
        sys.exit(f"raw/ already has {overwrite}; delete or rename those files first (this script never overwrites reviewed data)")
    if not todo:
        print("nothing to generate - every planned batch already exists in raw/")
        return

    system = load_system_prompt()
    cost, t_in, t_out = estimate(todo, len(system), args.model)
    print(f"{len(todo)} batches ({sum(b[4] for b in todo)} cases): {', '.join(b[0] for b in todo)}")
    print(f"model {args.model}: about {t_in:,} input + {t_out:,} output tokens  ->  estimated ${cost:.2f} (a retry adds about a batch's cost)")
    if args.model.startswith("gpt-4o") and not args.model.startswith("gpt-4o-mini"):
        print("note: gpt-4o is also the classifier under test; a different generator gives a fairer test")
    if args.dry_run:
        return
    if not args.yes:
        sys.exit("refusing to call the API without --yes (this bills your OpenAI account)")
    if cost > args.max_usd:
        sys.exit(f"estimate ${cost:.2f} is above --max-usd {args.max_usd}; raise the limit on purpose or pick fewer batches")

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    from langchain_core.callbacks import get_usage_metadata_callback
    from langchain_openai import ChatOpenAI

    kwargs = {"model": args.model, "timeout": 300, "max_retries": 2}
    if args.model.startswith(TEMPERATURE_OK):
        kwargs["temperature"] = 0.9
    llm = ChatOpenAI(**kwargs)

    spent, failed, saved = 0.0, [], []
    p_in, p_out = price(args.model)
    for batch in todo:
        bid, n = batch[0], batch[4]
        print(f"[{bid}] {batch[1]} {batch[2]}/{batch[3]} x{n} ...", flush=True)
        user = build(batch)  # rebuilt now: the AVOID list includes batches saved earlier in this run
        feedback, cases, final = None, None, None
        for attempt in (1, 2):
            try:
                with get_usage_metadata_callback() as u:
                    reply = call_model(llm, system, user, feedback)
                for m in u.usage_metadata.values():
                    spent += m.get("input_tokens", 0) / 1e6 * p_in + m.get("output_tokens", 0) / 1e6 * p_out
                cases = parse_array(reply.content if isinstance(reply.content, str) else str(reply.content))
                probs = check(cases, batch)
            except Exception as exc:  # noqa: BLE001
                probs, cases = [f"{type(exc).__name__}: {str(exc)[:200]}"], None
                reply = None
            if not probs:
                final = finalise(cases, batch)
                break
            feedback = "; ".join(probs)
            print(f"    attempt {attempt} rejected: {feedback[:300]}")
            if attempt == 2 and reply is not None:
                (RAW / "_failed").mkdir(exist_ok=True)
                (RAW / "_failed" / f"{bid}.txt").write_text(str(reply.content), encoding="utf-8")
            if spent > args.max_usd:
                break
        if final is None:
            failed.append(bid)
        else:
            (RAW / f"{bid}.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
            saved.append(bid)
            print(f"    saved raw/{bid}.json ({len(final)} cases)   running cost ${spent:.3f}")
        if spent > args.max_usd:
            print(f"stopping: running cost ${spent:.2f} passed --max-usd {args.max_usd}")
            break

    print(f"\nsaved {len(saved)} batches, failed {len(failed)}{(': ' + ', '.join(failed)) if failed else ''}; cost about ${spent:.3f}")
    print("next: review the cases in raw/, then python evaluation/emergency_set/merge_cases.py")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
