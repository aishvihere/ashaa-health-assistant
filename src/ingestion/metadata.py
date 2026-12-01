"""Join per-source citation fields (author, site) from config/sources.json
onto chunks produced by chunker.py.

author/site are source-level (same for every chunk from a given source) so
they live in sources.json, not duplicated per-chunk; title/date/url are
already document-level fields carried through from parsers.py. This module
is just the join between the two halves.

We are trying to merge citation template with Chunk from chunker : so that we have completely ready info for embedding,
and our embedder does not have to go look up the metadata everytime a chunk has to be vectorised
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.ingestion.chunker import Chunk

ROOT = Path(__file__).resolve().parents[2]
SOURCES_PATH = ROOT / "config" / "sources.json"


@dataclass
class Record:
    source_id: str
    doc_id: str
    chunk_index: int
    author: str | None
    site: str | None
    title: str | None
    date: str | None
    url: str
    heading: str | None
    text: str


@lru_cache
def _author_site_by_source() -> dict[str, tuple[str | None, str | None]]:
    """Read sources.json once, not once per chunk - thousands of chunks
    would otherwise re-parse the same small file thousands of times."""
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    return {s["id"]: (s.get("author"), s.get("site")) for s in sources}


def attach_metadata(chunk: Chunk) -> Record:
    author, site = _author_site_by_source().get(chunk.source_id, (None, None))
    return Record(
        source_id=chunk.source_id,
        doc_id=chunk.doc_id,
        chunk_index=chunk.chunk_index,
        author=author,
        site=site,
        title=chunk.title,
        date=chunk.date,
        url=chunk.url,
        heading=chunk.heading,
        text=chunk.text,
    )

def attach_metadata_batch(chunks: list[Chunk]) -> list[Record]:
    return [attach_metadata(c) for c in chunks]
