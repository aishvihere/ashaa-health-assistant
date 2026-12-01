"""Turn ParsedDoc sections into retrieval-sized chunks.

Chunks never cross a section boundary - a (heading, text) pair from
parsers.py is a real structural unit of the source document, and merging
across sections would blur distinct topics together (exactly what
layout-aware chunking is meant to avoid). A section's text is only split
further, sentence-aware, when it exceeds chunk_size on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import Settings, get_settings
from src.ingestion.parsers import ParsedDoc, parse_source

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
MIN_CHUNK_CHARS = 20  # below this, a chunk is a stray fragment, not real content


@dataclass
class Chunk:
    source_id: str
    doc_id: str
    title: str | None
    date: str | None
    url: str
    heading: str | None
    chunk_index: int
    text: str


def _split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for line in text.split("\n"):  # list items (from parsers.py) are already one per line
        parts.extend(_SENTENCE_SPLIT_RE.split(line))
    return [p.strip() for p in parts if p.strip()]


def _hard_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Character-window fallback for text with no sentence boundaries to pack
    by - e.g. a table with no punctuation. Not layout-aware, but bounded."""
    if len(text) <= chunk_size:
        return [text]
    step = chunk_size - overlap
    return [text[i:i + chunk_size] for i in range(0, len(text), step)]


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    sentences = _split_sentences(text)
    if not sentences:
        return _hard_split(text, chunk_size, overlap)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sent in sentences:
        if len(sent) > chunk_size:
            # one sentence alone exceeds chunk_size (e.g. an unpunctuated
            # table row) - flush what we have, then hard-split this sentence.
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            chunks.extend(_hard_split(sent, chunk_size, overlap))
            continue
        if current and current_len + 1 + len(sent) > chunk_size:
            chunks.append(" ".join(current))
            # seed the next chunk with trailing sentences totaling ~overlap chars
            carry: list[str] = []
            carry_len = 0
            for s in reversed(current):
                if carry_len + len(s) > overlap:
                    break
                carry.insert(0, s)
                carry_len += len(s) + 1
            current, current_len = carry, carry_len
        current.append(sent)
        current_len += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(doc: ParsedDoc, settings: Settings | None = None) -> list[Chunk]:
    settings = settings or get_settings()
    size = settings.chunking.chunk_size
    overlap = settings.chunking.chunk_overlap

    chunks: list[Chunk] = []
    idx = 0
    for heading, text in doc.sections:
        if not text.strip():
            continue
        pieces = [text] if len(text) <= size else _chunk_text(text, size, overlap)
        for piece in pieces:
            if len(piece) < MIN_CHUNK_CHARS:
                continue  # fragment with no standalone retrieval value - e.g. a stray table cell
            chunks.append(Chunk(doc.source_id, doc.doc_id, doc.title, doc.date, doc.url, heading, idx, piece))
            idx += 1
    return chunks


def chunk_source(source_id: str, settings: Settings | None = None) -> list[Chunk]:
    settings = settings or get_settings()
    out: list[Chunk] = []
    for doc in parse_source(source_id):
        out.extend(chunk_document(doc, settings))
    return out
