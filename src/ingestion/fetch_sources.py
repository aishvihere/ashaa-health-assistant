"""Fetch raw source documents listed in config/sources.json into data/raw/<id>/.

Run from the repo root:
    python -m src.ingestion.fetch_sources --dry-run
    python -m src.ingestion.fetch_sources --source medlineplus
    python -m src.ingestion.fetch_sources --source who --follow-pdfs

Design rules:
  * The manifest is the single source of truth. ingest.py reads the same file.
  * Only fetch what the manifest names. Homepages are not useful for RAG, so
    crawl-type sources need exact `seed_urls` added to their manifest entry.
  * A source with a truthy `license_check` is skipped until you set
    `"license_reviewed": true` on it, after reading its terms.
  * Respect robots.txt, rate-limit, identify yourself, never overwrite silently.
  * Anything you download by hand into data/raw/<id>/ is picked up by ingest too.
"""
from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "config" / "sources.json"
RAW = ROOT / "data" / "raw"

load_dotenv(ROOT / ".env")

CONTACT = os.getenv("FETCH_CONTACT", "contact-not-set")
USER_AGENT = f"ASHAA-research-fetcher/0.1 ({CONTACT})"
DELAY_SECONDS = 1.5
TIMEOUT = 30
REQUIRED_KEYS = {"id", "name", "tier", "url", "access"}
MPLUS_ZIP = re.compile(r"mplus_topics_compressed_(\d{4}-\d{2}-\d{2})\.zip")
EXT_BY_TYPE = {"application/pdf": ".pdf", "text/html": ".html", "application/xml": ".xml",
               "text/xml": ".xml", "application/zip": ".zip"}


# ---------- manifest ----------

def load_manifest(path: Path = MANIFEST) -> list[dict]:
    sources = json.loads(path.read_text(encoding="utf-8"))
    ids = [s.get("id") for s in sources]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source ids in manifest")
    for s in sources:
        missing = REQUIRED_KEYS - s.keys()
        if missing:
            raise ValueError(f"Source {s.get('id', '?')} is missing keys: {sorted(missing)}")
    return sources


def blocked_by_license(src: dict) -> bool:
    return bool(src.get("license_check")) and not src.get("license_reviewed")


# ---------- pure helpers (unit-tested) ----------

def latest_mplus_zip(html: str, base_url: str) -> str | None:
    """Return the URL of the newest compressed MedlinePlus topics zip on xml.html."""
    best: tuple[str, str] | None = None
    for a in BeautifulSoup(html, "lxml").find_all("a", href=True):
        m = MPLUS_ZIP.search(a["href"])
        if m and (best is None or m.group(1) > best[0]):
            best = (m.group(1), urljoin(base_url, a["href"]))
    return best[1] if best else None


def discover_pdf_links(html: str, base_url: str, limit: int) -> list[str]:
    """Same-site links ending in .pdf, de-duplicated, capped at `limit`."""
    base_host = urlparse(base_url).netloc.removeprefix("www.")
    found: list[str] = []
    for a in BeautifulSoup(html, "lxml").find_all("a", href=True):
        url = urljoin(base_url, a["href"]).split("#")[0]
        p = urlparse(url)
        if p.path.lower().endswith(".pdf") and p.netloc.removeprefix("www.").endswith(base_host):
            if url not in found:
                found.append(url)
    return found[:limit]


def filename_for(url: str, content_type: str) -> str:
    path = urlparse(url).path
    stem = Path(path).name or "index"
    if Path(stem).stem == "index" and "/" in path.strip("/"):
        # many sites (CDC, ...) serve every page as .../<topic>/index.html: use the whole path, otherwise
        # different pages overwrite each other under the same file name
        stem = path.strip("/").replace("/", "_")
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)
    ext = EXT_BY_TYPE.get(content_type.split(";")[0].strip().lower(), "")
    if ext and not stem.lower().endswith(ext):
        stem += ext
    return stem or hashlib.sha256(url.encode()).hexdigest()[:16]


# ---------- polite HTTP ----------

class Fetcher:
    def __init__(self) -> None:
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        self._robots: dict[str, RobotFileParser | None] = {}
        self._last = 0.0

    def _allowed(self, url: str) -> bool:
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self._robots:
            rp = RobotFileParser()
            try:
                r = self.s.get(f"{origin}/robots.txt", timeout=TIMEOUT)
                if r.status_code == 404:
                    rp.parse([])
                elif r.ok:
                    rp.parse(r.text.splitlines())
                else:
                    rp = None  # cannot confirm permission: do not fetch
            except requests.RequestException:
                rp = None
            self._robots[origin] = rp
        rp = self._robots[origin]
        return bool(rp and rp.can_fetch(USER_AGENT, url))

    def get(self, url: str, retries: int = 3) -> requests.Response | None:
        if not self._allowed(url):
            print(f"  skip (robots.txt disallows or unreadable): {url}")
            return None
        for attempt in range(1, retries + 1):
            wait = DELAY_SECONDS - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.s.get(url, timeout=TIMEOUT)
                if r.status_code >= 500 and attempt < retries:
                    time.sleep(2 ** attempt)
                    continue
                if not r.ok:
                    print(f"  failed ({r.status_code}): {url}")
                    return None
                return r
            except requests.RequestException as e:
                if attempt == retries:
                    print(f"  failed ({type(e).__name__}): {url}")
                    return None
                time.sleep(2 ** attempt)
        return None


# ---------- storage + provenance ----------

class SourceDir:
    """data/raw/<id>/ with a fetch log, so every chunk can be traced to a URL and date."""

    def __init__(self, src: dict) -> None:
        self.src = src
        self.dir = RAW / src["id"]
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "_source.json").write_text(json.dumps(src, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log_path = self.dir / "_fetch_log.json"
        self.log: list[dict] = json.loads(self.log_path.read_text()) if self.log_path.exists() else []

    def already_have(self, url: str) -> bool:
        return any(e["url"] == url and (self.dir / e["file"]).exists() for e in self.log)

    def save(self, url: str, r: requests.Response, name: str | None = None) -> Path:
        path = self.dir / (name or filename_for(url, r.headers.get("Content-Type", "")))
        path.write_bytes(r.content)
        self.log = [e for e in self.log if e["url"] != url]
        self.log.append({"url": url, "file": path.name, "bytes": len(r.content),
                         "sha256": hashlib.sha256(r.content).hexdigest(),
                         "content_type": r.headers.get("Content-Type", ""),
                         "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        self.log_path.write_text(json.dumps(self.log, indent=2), encoding="utf-8")
        return path


# ---------- per-source handlers ----------

def fetch_medlineplus(src: dict, f: Fetcher, force: bool) -> int:
    listing = (src.get("extra_urls") or [src["url"]])[0]
    page = f.get(listing)
    if not page:
        return 0
    zip_url = latest_mplus_zip(page.text, listing)
    if not zip_url:
        print("  could not find a compressed topics zip on the listing page")
        return 0
    sd = SourceDir(src)
    if sd.already_have(zip_url) and not force:
        print(f"  have latest already: {zip_url}")
        return 0
    r = f.get(zip_url)
    if not r:
        return 0
    sd.save(zip_url, r)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(sd.dir)
    print(f"  fetched and extracted {zip_url}")
    print("  reminder: MedlinePlus asks that you credit MedlinePlus.gov when using this data")
    return 1


def fetch_seed_urls(src: dict, f: Fetcher, force: bool, follow_pdfs: bool, max_pdfs: int) -> int:
    seeds = src.get("seed_urls") or []
    sd = SourceDir(src)
    if not seeds:
        print(f"  no seed_urls. Add exact document URLs to the manifest, or drop files into {sd.dir}")
        return 0
    count = 0
    for url in seeds:
        if sd.already_have(url) and not force:
            continue
        r = f.get(url)
        if not r:
            continue
        sd.save(url, r)
        count += 1
        if follow_pdfs and "html" in r.headers.get("Content-Type", ""):
            for pdf in discover_pdf_links(r.text, url, max_pdfs):
                if sd.already_have(pdf) and not force:
                    continue
                pr = f.get(pdf)
                if pr:
                    sd.save(pdf, pr)
                    count += 1
    return count


def fetch_source(src: dict, f: Fetcher, args: argparse.Namespace) -> int:
    if src["id"] == "medlineplus":
        return fetch_medlineplus(src, f, args.force)
    return fetch_seed_urls(src, f, args.force, args.follow_pdfs, args.max_pdfs)


# ---------- CLI ----------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--source", action="append", help="source id (repeatable); default all")
    ap.add_argument("--force", action="store_true", help="re-download files already in the fetch log")
    ap.add_argument("--follow-pdfs", action="store_true", help="also download same-site PDFs linked from seed pages")
    ap.add_argument("--max-pdfs", type=int, default=20, help="cap on linked PDFs per seed page")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, make no network calls")
    args = ap.parse_args(argv)

    sources = load_manifest(args.manifest)
    wanted = set(args.source or [s["id"] for s in sources])
    unknown = wanted - {s["id"] for s in sources}
    if unknown:
        print(f"Unknown source ids: {sorted(unknown)}", file=sys.stderr)
        return 2
    if CONTACT == "contact-not-set" and not args.dry_run:
        print("Set FETCH_CONTACT (an email or URL) so site owners can reach you.", file=sys.stderr)
        return 2

    f = Fetcher()
    for src in sources:
        if src["id"] not in wanted:
            continue
        print(f"[{src['id']}] {src['name']} (tier {src['tier']}, access: {src['access']})")
        if blocked_by_license(src):
            print('  skipped: read the terms, then set "license_reviewed": true in the manifest')
            continue
        if args.dry_run:
            n = len(src.get("seed_urls") or [])
            print(f"  would fetch: {'latest bulk XML zip' if src['id'] == 'medlineplus' else f'{n} seed url(s)'}")
            continue
        print(f"  done, {fetch_source(src, f, args)} new file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())