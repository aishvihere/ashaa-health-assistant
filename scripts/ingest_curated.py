"""Ingest ONLY chosen parts of manually added documents, as listed in
data/raw/<source>/_ingest_rules.json - for sources like `journal_articles`
where a document mixes content we want (cut-offs, units, interpretation)
with content we deliberately do not store (dosing/treatment regimens in a
clinician-facing article that a patient-facing assistant must not relay).

Run from the repo root:
    python scripts/ingest_curated.py --source journal_articles --dry-run   # print what would be stored
    python scripts/ingest_curated.py --source journal_articles             # embed + upsert

Rules file (JSON), keyed by the document's file name:
{
  "PMC11964374.html": {
    "keep_sections": ["Abstract", ...],              # heading text, whitespace-insensitive
    "truncate_after": {"Table 1.": "Clinical question 2"},   # drop everything from this phrase on
    "drop_recommendations": [5, 6],                  # drop "Recommendation N: ..." pieces entirely
    "drop_first_sentence_of_recommendations": [11],  # keep the narrative that follows
    "drop_sentences_matching": "regex",              # sentence-level filter on what is left
    "include_sentences_from": {"Table 2.": "regex"}  # keep only matching sentences of a section not otherwise kept
  }
}

Additive and idempotent: point ids are deterministic (source:doc:chunk), so
re-running overwrites the same points and never touches other sources.
Documents WITHOUT an entry in the rules file are not ingested by this script.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.ingestion.chunker import chunk_document  # noqa: E402
from src.ingestion.metadata import attach_metadata_batch  # noqa: E402
from src.ingestion.parsers import ParsedDoc, parse_source  # noqa: E402

RAW = ROOT / "data" / "raw"
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_REC = re.compile(r"(?=Recommendation \d+:)")


def _norm(s: str | None) -> str:
    return re.sub(r"\s+", "", s or "").lower()


def _apply_rules(doc: ParsedDoc, rules: dict) -> ParsedDoc:
    keep = {_norm(h) for h in rules["keep_sections"]}
    truncate = {_norm(h): phrase for h, phrase in rules.get("truncate_after", {}).items()}
    drop_recs = set(rules.get("drop_recommendations", []))
    trim_recs = set(rules.get("drop_first_sentence_of_recommendations", []))
    drop_re = re.compile(rules["drop_sentences_matching"], re.I) if rules.get("drop_sentences_matching") else None

    sections = []
    for heading, text in doc.sections:
        key = _norm(heading)
        if key not in keep:
            continue
        if key in truncate and truncate[key] in text:
            text = text.split(truncate[key], 1)[0]
        pieces = []
        for piece in _REC.split(text):
            m = re.match(r"Recommendation (\d+):", piece)
            if m:
                n = int(m.group(1))
                if n in drop_recs:
                    continue
                if n in trim_recs:
                    parts = _SENTENCE.split(piece, maxsplit=1)
                    piece = parts[1] if len(parts) > 1 else ""
            pieces.append(piece)
        text = " ".join(pieces)
        if drop_re:
            text = " ".join(s for s in _SENTENCE.split(text) if not drop_re.search(s))
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            sections.append((heading.strip() if heading else heading, text))

    # pull just the matching sentences from sections that are otherwise NOT kept
    # (e.g. a toxicity cut-off sitting inside a dosing-heavy table)
    for heading, text in doc.sections:
        pattern = next((pat for h, pat in rules.get("include_sentences_from", {}).items() if _norm(h) == _norm(heading)), None)
        if pattern:
            hits = [x for x in _SENTENCE.split(re.sub(r"\s+", " ", text)) if re.search(pattern, x)]
            if hits:
                sections.append((heading.strip() + " (selected statements)", " ".join(hits)))
    return dataclasses.replace(doc, sections=sections)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rules_path = RAW / args.source / "_ingest_rules.json"
    if not rules_path.exists():
        print(f"no rules file: {rules_path}")
        return 1
    rules = json.loads(rules_path.read_text(encoding="utf-8"))

    chunks = []
    for doc in parse_source(args.source):
        if doc.doc_id not in rules:
            print(f"skipping {doc.doc_id}: no entry in {rules_path.name}")
            continue
        curated = _apply_rules(doc, rules[doc.doc_id])
        doc_chunks = chunk_document(curated)
        print(f"{doc.doc_id}: kept {len(curated.sections)} section(s), {sum(len(t) for _, t in curated.sections)} chars -> {len(doc_chunks)} chunk(s)")
        chunks.extend(doc_chunks)

    leaks = [c.chunk_index for c in chunks
             if re.search(r"(^|[^A-Za-z])IU($|[^A-Za-z])|IU/|dose|dosing|bolus|loading", c.text, re.I)]
    print(f"dosing-term check: {'CLEAN' if not leaks else 'FOUND in chunks ' + str(leaks)}")
    for c in chunks:
        print(f"\n--- chunk {c.chunk_index} | {c.heading} | {len(c.text)} chars\n{c.text}")

    if args.dry_run:
        print("\n[dry run] nothing embedded or stored.")
        return 0

    from src.vectorstore.qdrant_client import upsert_records  # noqa: E402 - needs OPENAI_API_KEY + Qdrant

    n = upsert_records(attach_metadata_batch(chunks))
    print(f"\nupserted {n} point(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
