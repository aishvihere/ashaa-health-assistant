"""Ingest ONLY the named documents of one source (no re-parsing of what is already stored).

    python scripts/ingest_docs.py --source icmr --docs A.pdf,B.pdf --dry-run
    python scripts/ingest_docs.py --source icmr --docs A.pdf,B.pdf --dose-filter B.pdf

For each document: parse (the project parser) -> chunk -> attach metadata -> upsert.
Documents must already be recorded in data/raw/<source>/_fetch_log.json (run
`python -m src.ingestion.register_manual --source <id>` first), which is where the
url, title and date come from. The registered TITLE replaces the parser's guess, so
citations read "<title>" and not a PDF-metadata fragment.

--dose-filter lists clinician-facing documents (treatment guidelines) where a
patient-facing assistant should not relay drug regimens: any chunk with
>= --dose-min dosing tokens (e.g. "50-100 mg", "OD", "BD", "mg/kg", "once daily")
is dropped, and the count is printed. It is a heuristic filter, not a guarantee -
single dose mentions inside prose survive. Nutrition documents (RDA tables use mg
for NUTRIENTS) should not be listed there.

Additive and idempotent: point ids are deterministic (source:doc:chunk_index).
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
from src.ingestion.parsers import RAW, parse_html, parse_pdf  # noqa: E402

DOSE = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:-|–|to)?\s?\d*(?:\.\d+)?\s?(?:mg|mcg|µg|ug|IU|ml|mL|g)(?:/kg|/day|/dose|/d)?\b"
    r"|\b(?:OD|BD|BID|TDS|TID|QID|q\d+h|once daily|twice daily|thrice daily)\b"
)


def dose_heavy(text: str, minimum: int) -> bool:
    return len(DOSE.findall(text)) >= minimum


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--docs", required=True, help="comma-separated file names inside data/raw/<source>/")
    ap.add_argument("--dose-filter", default="", help="comma-separated subset of --docs to apply the dosing filter to")
    ap.add_argument("--dose-min", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folder = RAW / args.source
    log = {e["file"]: e for e in json.loads((folder / "_fetch_log.json").read_text(encoding="utf-8"))}
    wanted = [d.strip() for d in args.docs.split(",") if d.strip()]
    filtered = {d.strip() for d in args.dose_filter.split(",") if d.strip()}
    missing = [d for d in wanted if d not in log or not (folder / d).exists()]
    if missing:
        print(f"not registered / not on disk: {missing} - run register_manual first")
        return 1

    all_chunks = []
    for name in wanted:
        entry = log[name]
        path, ext = folder / name, Path(name).suffix.lower()
        kw = dict(source_id=args.source, url=entry.get("url") or "", known_date=entry.get("date") or None)
        doc = parse_pdf(path, **kw) if ext == ".pdf" else parse_html(path, **kw)
        if entry.get("title"):
            doc = dataclasses.replace(doc, title=entry["title"])
        chunks = chunk_document(doc)
        dropped = 0
        if name in filtered:
            kept = [c for c in chunks if not dose_heavy(c.text, args.dose_min)]
            dropped = len(chunks) - len(kept)
            chunks = kept
            for i, c in enumerate(chunks):  # keep chunk indices contiguous so point ids stay stable on re-runs
                c.chunk_index = i
        print(f"{name}: {len(chunks)} chunk(s)" + (f", dropped {dropped} dose-heavy" if name in filtered else "") + f" | title: {doc.title}")
        all_chunks.extend(chunks)

    print(f"\ntotal chunks to store: {len(all_chunks)}")
    if args.dry_run:
        print("[dry run] nothing embedded or stored.")
        return 0

    from src.vectorstore.qdrant_client import upsert_records  # noqa: E402

    n = upsert_records(attach_metadata_batch(all_chunks))
    print(f"upserted {n} point(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
