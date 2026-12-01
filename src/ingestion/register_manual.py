"""Register manually downloaded files so they have provenance like fetched ones.

Run from the repo root:
    python -m src.ingestion.register_manual               # all sources
    python -m src.ingestion.register_manual --source who

For each data/raw/<id>/ folder it:
  1. creates _manual.csv (file,url,title) if missing, listing files that need a URL
  2. records every file (size, sha256, date) in _fetch_log.json, marked manual
  3. warns about folders that are not manifest ids (for example 'ipc' instead of 'ipc_nfi')

Fill in the url and title columns of _manual.csv, then run it again: entries
update in place. Files the fetcher downloaded are left alone.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mimetypes
from datetime import datetime, timezone
from pathlib import Path

from src.ingestion import fetch_sources as fs

DOC_EXTS = {".pdf", ".html", ".htm", ".txt", ".csv", ".docx", ".xlsx", ".xml"}
SIDECAR = "_manual.csv"


def manual_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith("_") and p.suffix.lower() in DOC_EXTS)


def read_sidecar(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        rows = {}
        for r in csv.DictReader(f):
            r = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
            if r.get("file"):
                rows[r["file"]] = r
        return rows


def write_sidecar(path: Path, rows: dict[str, dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "url", "title", "date"])
        w.writeheader()
        for name in sorted(rows):
            r = rows[name]
            w.writerow({"file": name, "url": r.get("url") or "", "title": r.get("title") or "",
                        "date": r.get("date") or ""})


def skipped_files(folder: Path) -> list[str]:
    """Visible files that are not document types, e.g. .xml or .zip bulk files."""
    return sorted(p.name for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith("_") and p.suffix.lower() not in DOC_EXTS)


def register_source(src: dict) -> tuple[int, int]:
    """Returns (files registered, files still missing a url)."""
    sd = fs.SourceDir(src)
    files = manual_files(sd.dir)
    sidecar = sd.dir / SIDECAR

    rows = read_sidecar(sidecar)
    for p in files:
        rows.setdefault(p.name, {"file": p.name, "url": "", "title": "", "date": ""})
    rows = {name: r for name, r in rows.items() if (sd.dir / name).exists()}

    fetched = {e["file"] for e in sd.log if not e.get("manual")}
    sd.log = [e for e in sd.log if not e.get("manual") or (sd.dir / e["file"]).exists()]
    for p in files:
        if p.name in fetched:
            continue
        data = p.read_bytes()
        entry = {
            "url": rows[p.name]["url"] or None,
            "file": p.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "content_type": mimetypes.guess_type(p.name)[0] or "",
            "fetched_at": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "manual": True,
            "title": rows[p.name]["title"] or None,
            "date": rows[p.name].get("date") or None,
        }
        sd.log = [e for e in sd.log if e["file"] != p.name] + [entry]

    sd.log_path.write_text(json.dumps(sd.log, indent=2), encoding="utf-8")
    write_sidecar(sidecar, rows)
    missing = sum(1 for p in files if p.name not in fetched and not rows[p.name]["url"])
    return len(files), missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=fs.MANIFEST)
    ap.add_argument("--source", action="append", help="source id (repeatable); default all")
    args = ap.parse_args(argv)

    sources = fs.load_manifest(args.manifest)
    ids = {s["id"] for s in sources}

    if fs.RAW.exists():
        for d in sorted(p for p in fs.RAW.iterdir() if p.is_dir() and not p.name.startswith("_")):
            if d.name not in ids:
                print(f"WARNING: data/raw/{d.name}/ is not a manifest id, so ingest will ignore it. "
                      f"Rename it to one of {sorted(ids)}.")

    wanted = set(args.source or ids)
    for s in sources:
        if s["id"] not in wanted:
            continue
        if not (fs.RAW / s["id"]).is_dir():
            print(f"[{s['id']}] no folder yet")
            continue
        n, missing = register_source(s)
        line = f"[{s['id']}] {n} file(s) recorded"
        if missing:
            line += f", {missing} still need a url in data/raw/{s['id']}/{SIDECAR}"
        print(line)
        skipped = skipped_files(fs.RAW / s["id"])
        if skipped:
            print(f"  not registered here (not document types): {', '.join(skipped)}")
            print("  .xml and .zip bulk files are tracked by the fetcher's log or read directly by ingest")
        if fs.blocked_by_license(s):
            print('  note: license not marked reviewed; ingest will skip this source until you set "license_reviewed": true')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())