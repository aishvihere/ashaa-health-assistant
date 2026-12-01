"""Turn raw downloaded files into clean, structured text.

Each parser returns ParsedDoc(s) with `sections` as (heading, text) pairs
rather than one flat string, so chunker.py can chunk by section/heading
instead of fixed-size character windows.

title and date are never fabricated: title always comes from whatever the
heading logic actually finds (no PDF-metadata guesswork), and date is None
unless the source reliably states one - a wrong auto-detected date is worse
than an honest "no date" in a clinical citation.
"""
from __future__ import annotations

import bisect
import html
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from bs4 import BeautifulSoup
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")


def _clean_ws(text: str) -> str:
    """Collapse the space-before-punctuation artifact left by joining text
    across inline tag boundaries with a literal space separator."""
    return _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)


# Some PDFs render bullet points using a custom icon/dingbat font whose glyph
# maps to a Private Use Area codepoint (e.g. U+F06C) instead of a real bullet
# character - pdfplumber extracts the raw codepoint since there's no "correct"
# Unicode translation for a custom font glyph. Normalize any PUA character to
# a plain bullet rather than leaving the literal codepoint in the text.
_PUA_RE = re.compile(r"[-]")


def _clean_pua(text: str) -> str:
    return _PUA_RE.sub("•", text)


# Some PDFs use a C0 control character (e.g. U+0001) as a word-separator
# glyph in a custom font, instead of a real space - unlike the PUA bullet
# case, this one reads correctly as whitespace, not a bullet (e.g.
# "GUIDELINE\x014" is "GUIDELINE 4"). These codepoints are never legitimate
# in real text, so replacing them with a space and collapsing repeats is safe.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]+")


def _clean_control_chars(text: str) -> str:
    return re.sub(r" {2,}", " ", _CONTROL_CHAR_RE.sub(" ", text)).strip()


# ICMR's DGI_2024.pdf prints "ICMR-National Institute of Nutrition <page>
# Dietary Guidelines for Indians" as a running footer on every page -
# specific to this document's own template, not a generic rule. Found via
# retrieval testing: this phrase lexically overlaps "Indian guidelines" and
# "Nutrition" in many real queries, so these footer lines were scoring
# HIGHER than genuinely relevant content for some queries despite having
# zero informational content - both as their own isolated chunks, and
# injected mid-sentence into otherwise-good chunks wherever a page
# boundary happened to fall. Stripped at the line level, not just filtered
# by chunk length, since the inline-injection case isn't short enough for
# a length filter to catch.
_ICMR_RUNNING_FOOTER_RE = re.compile(r"ICMR-National Institute of Nutrition \d+ Dietary Guidelines for Indians")


def _strip_running_footer(text: str) -> str:
    return re.sub(r" {2,}", " ", _ICMR_RUNNING_FOOTER_RE.sub(" ", text)).strip()

HEADING_RATIO = 1.15  # a line's font size must exceed body size by this much to count as a heading

# A real bounded data table (diet chart, etc.) doesn't span almost the whole
# page. find_tables() can misread a decorative border/box as a table - reject
# anything implausibly large rather than let it swallow real content.
MAX_TABLE_AREA_FRACTION = 0.6

# A sidebar/callout box (e.g. a "did you know" aside) printed alongside the
# main body text, covering only part of the page height - not a full-page
# 2-column split, which _detect_column_split assumes. Found via retrieval
# testing: ICMR's water-intake guideline (page 106 of DGI_2024.pdf) sits
# next to exactly this kind of box, and went undetected - the box's words
# and same-height body words got merged into one garbled line by
# _cluster_lines' purely Y-based grouping, since there's no single
# full-page column gutter for _detect_column_split to find. Thresholds
# distinguish a real sidebar (prose-sized) from a bullet glyph, underline,
# or table-cell border rect, which are also just pdfplumber "rects".
MIN_BOX_WIDTH = 150.0   # pt
MIN_BOX_HEIGHT = 80.0   # pt

# WHO fact sheets print a "<D Month YYYY> ... Reading time:" line near the top of
# page 1 - specific to WHO's own template, not a generic "find any date" rule.
# Matched loosely (not strict adjacency): pdfplumber's row-grouping can split one
# visual line into two buckets on sub-pixel position differences, scrambling order.
_DATE_RE = re.compile(r"\b(\d{1,2}\s+[A-Za-z]+\s+\d{4})\b")

# Last-resort fallback when nothing better is found: a plausible year in the
# filename itself (e.g. "DGI_2024.pdf" -> "2024"). Weaker than a real date -
# only a year, and only used when no other signal exists. Digit-specific
# lookarounds, not \b: "_" counts as a word character, so \b wouldn't match
# the boundary between "_" and "2024" in a name like "DGI_2024".
_YEAR_IN_FILENAME_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")


@dataclass
class ParsedDoc:
    source_id: str
    doc_id: str
    title: str | None
    date: str | None
    url: str
    sections: list[tuple[str | None, str]]


# ---------- PDF ----------

def _detect_column_split(words: list[dict], page_width: float) -> float | None:
    """Return an x-coordinate splitting a two-column page, if a contiguous
    run of near-empty bins (a real gutter) exists in the middle third of the
    page. None means treat the page as single-column (the common case -
    e.g. WHO/CDC fact sheets).

    "Near-empty" (<=1 word-start per bin), not strictly zero: some gutters
    are soft rather than perfectly clean (a stray word edge can land in the
    gap). This is safe to loosen because _split_is_valid's gap check is the
    real safety net against a bad split, not this density threshold alone -
    a wider, more permissive run here just gives more candidates for that
    check to accept or reject on actual evidence.
    """
    if not words:
        return None
    bin_width = 10
    # lo must align to the same bin_width grid as `counts`'s keys below
    # (int(x0 // bin_width) * bin_width) - an unaligned start silently reads
    # phantom "empty" bins wherever the two grids don't coincide, finding
    # gutters that aren't really there.
    lo = int(page_width * 0.35) // bin_width * bin_width
    hi = page_width * 0.65
    counts: dict[int, int] = {}
    for w in words:
        b = int(w["x0"] // bin_width) * bin_width
        counts[b] = counts.get(b, 0) + 1

    best_run: list[int] = []
    cur_run: list[int] = []
    for b in range(int(lo), int(hi), bin_width):
        if counts.get(b, 0) <= 1:
            cur_run.append(b)
            if len(cur_run) > len(best_run):
                best_run = cur_run
        else:
            cur_run = []
    if len(best_run) < 2:
        # need a real gutter, not a one-bin fluke. >=20pt (2 bins) rather
        # than the originally-tried >=30pt (3 bins) - found via retrieval
        # testing that a genuine 2-column page can have a gutter this
        # narrow (ICMR's water-intake page: real gutter was ~20pt and got
        # rejected here, so _split_is_valid's own 20pt min_gap check never
        # even got a candidate to validate). Numerically matches
        # _split_is_valid's min_gap=20.0 default, which is the actual
        # safety net against a bad split - this is just the prefilter.
        return None
    return best_run[len(best_run) // 2] + bin_width / 2


def _split_is_valid(words: list[dict], split: float, min_gap: float = 20.0, max_violation_rate: float = 0.2) -> bool:
    """A row with words on both sides of the split isn't automatically
    invalid - two independent columns can coincidentally share a row height
    (e.g. a short line in each column lining up), which is fine. What's
    actually invalid is one continuous sentence straddling the gutter with
    normal word-spacing at the crossing point. Distinguish the two by the
    gap size right at the split: a real gutter-width gap means separate
    columns; an ordinary word-spacing gap means it's one sentence.

    Tolerates a small minority of violating rows rather than rejecting on
    the first one - found via retrieval testing: a page can have a single
    full-width heading/intro line ABOVE a genuinely 2-column body (common
    real-world layout), and that one line's normal word-spacing crosses
    the split just like any other sentence would. Rejecting the whole page
    over that one row threw out an otherwise-valid 2-column read (ICMR's
    water-intake page: 1 violating row out of 11 crossing rows, the rest
    with real ~20-40pt column gaps). max_violation_rate=0.2 tolerates that
    without also accepting a page that's genuinely single-column
    throughout (which would show violations on most or all crossing rows,
    not just one outlier)."""
    rows: dict[int, list[dict]] = {}
    for w in words:
        rows.setdefault(round(w["top"]), []).append(w)

    crossing_rows = 0
    violations = 0
    for row in rows.values():
        before = [w for w in row if w["x0"] < split]
        after = [w for w in row if w["x0"] >= split]
        if before and after:
            crossing_rows += 1
            gap = min(w["x0"] for w in after) - max(w["x1"] for w in before)
            if gap < min_gap:
                violations += 1
    if crossing_rows == 0:
        return True
    return (violations / crossing_rows) <= max_violation_rate


LINE_TOP_TOLERANCE = 3.0  # points

# A small glyph (e.g. a bullet rendered at 7pt next to 10pt body text) often
# has a slightly different baseline than the text beside it - close enough
# visually to be the same line, but a strict round(top) bucket can land it
# one bucket away, splitting one line into two and scrambling word order
# once the pieces get re-sorted. Cluster by tolerance instead of rounding.
def _cluster_lines(words: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for w in sorted(words, key=lambda w: w["top"]):
        if out and abs(w["top"] - out[-1][0]["top"]) <= LINE_TOP_TOLERANCE:
            out[-1].append(w)
        else:
            out.append([w])
    return out


def _undouble_chars(word: str) -> str:
    """Some PDFs render a stylized heading with every glyph doubled for a
    faux-bold effect (pdfplumber's .chars shows clean single glyphs, so this
    happens inside extract_words()'s own word-building for this font).
    Detected by a signal no real word has: every consecutive character pair
    in the token is identical ("DDIIEETTAARRYY") - collapsing that is safe
    precisely because it practically never happens by chance in real text."""
    if len(word) < 2 or len(word) % 2 != 0:
        return word
    pairs = (word[i:i + 2] for i in range(0, len(word), 2))
    if all(p[0] == p[1] for p in pairs):
        return word[0::2]
    return word


def _lines_in_region(words: list[dict]) -> list[tuple[str, float, float]]:
    """Group words into visual lines: (text, max font size, top)."""
    out = []
    for row in _cluster_lines(words):
        row_sorted = sorted(row, key=lambda w: w["x0"])
        text = _clean_pua(" ".join(_clean_control_chars(_undouble_chars(w["text"])) for w in row_sorted).strip())
        text = _strip_running_footer(text)
        if text:
            out.append((text, max(w["size"] for w in row), min(w["top"] for w in row)))
    return out


def _format_table(rows: list[list[str | None]]) -> str:
    """Natural-language-ish rows ("Header: value, Header2: value2") read far
    better for embedding/retrieval than a raw pipe-separated table dump - a
    question like "how much rice for a 6 month old" matches prose, not a grid."""
    cleaned = [[(c or "").strip() for c in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return ""
    header, *body = cleaned
    has_header = any(header)
    out_lines = []
    for row in body:
        if has_header and len(row) == len(header):
            parts = [f"{h}: {v}" for h, v in zip(header, row) if h and v]
            out_lines.append(", ".join(parts) if parts else " | ".join(c for c in row if c))
        else:
            out_lines.append(" | ".join(c for c in row if c))
    return "\n".join(out_lines)


def _dedupe_words(words: list[dict]) -> list[dict]:
    """Some PDFs draw the same glyph twice at the exact same position for a
    faux-bold/shadow effect (seen on ICMR's title and a CDC sub-bullet dash).
    No legitimate PDF draws identical text at identical coordinates twice -
    collapse exact (text, x0, top) duplicates to one."""
    seen: set[tuple[str, float, float]] = set()
    out = []
    for w in words:
        key = (w["text"], round(w["x0"], 1), round(w["top"], 1))
        if key in seen:
            continue
        seen.add(key)
        out.append(w)
    return out


def _word_in_bbox(w: dict, bbox: tuple[float, float, float, float]) -> bool:
    x0, top, x1, bottom = bbox
    cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
    return x0 <= cx <= x1 and top <= cy <= bottom


def _bboxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax0, atop, ax1, abottom = a
    bx0, btop, bx1, bbottom = b
    return ax0 < bx1 and bx0 < ax1 and atop < bbottom and btop < abottom


def _detect_box_regions(
    rects: list[dict], table_bboxes: list[tuple[float, float, float, float]], page_area: float,
) -> list[tuple[float, float, float, float]]:
    """Sidebar/callout boxes on the page - see MIN_BOX_WIDTH/HEIGHT's
    comment for why these need separate handling from ordinary body text.
    Rejects anything too small to plausibly hold real prose (a bullet
    glyph, an underline, a table-cell border), too large to be a sidebar
    (a decorative full-page border), or already claimed by a table."""
    boxes: list[tuple[float, float, float, float]] = []
    for r in rects:
        x0, top, x1, bottom = r["x0"], r["top"], r["x1"], r["bottom"]
        width, height = x1 - x0, bottom - top
        if width < MIN_BOX_WIDTH or height < MIN_BOX_HEIGHT:
            continue
        if page_area > 0 and width * height > page_area * MAX_TABLE_AREA_FRACTION:
            continue
        bbox = (x0, top, x1, bottom)
        if any(_bboxes_overlap(bbox, t) for t in table_bboxes):
            continue
        boxes.append(bbox)
    return boxes


def _pdf_lines(pdf: pdfplumber.PDF) -> list[tuple[str, float, int]]:
    """One entry per visual line: (text, max font size on that line, page number),
    in reading order - full left column top-to-bottom, then full right column,
    for two-column pages (common in longer guideline PDFs; WHO/CDC fact sheets
    are single-column and hit the None branch below unchanged).

    Tables (e.g. diet-quantity charts in ICMR's guideline) are detected and
    formatted separately via find_tables()/extract_tables() - their words are
    excluded from the normal word stream (so they don't also come out as
    garbled prose) and the formatted table text is merged back in at its
    approximate vertical position, tagged with size=-1.0 so parse_pdf's
    heading-size check always treats it as body content, never a heading.

    Per-page try/except: some PDFs have a malformed content stream on one page
    that crashes pdfminer - skip that page rather than losing the whole document.
    """
    lines: list[tuple[str, float, int]] = []
    for page_num, page in enumerate(pdf.pages, start=1):
        try:
            tables = page.find_tables()
        except Exception:
            tables = []
        page_area = page.width * page.height
        table_entries: list[tuple[float, str]] = []  # (top, formatted text)
        table_bboxes: list[tuple[float, float, float, float]] = []
        for t in tables:
            x0, top, x1, bottom = t.bbox
            if page_area > 0 and (x1 - x0) * (bottom - top) > page_area * MAX_TABLE_AREA_FRACTION:
                continue  # a "table" this big is a decorative border/layout element, not real data
            try:
                formatted = _format_table(t.extract())
            except Exception:
                continue
            if formatted:
                table_bboxes.append(t.bbox)
                table_entries.append((t.bbox[1], formatted))

        try:
            words = page.extract_words(extra_attrs=["size"])
        except Exception:
            words = []
        if not words and not table_entries:
            continue
        words = _dedupe_words(words)
        words = [w for w in words if not any(_word_in_bbox(w, b) for b in table_bboxes)]

        # Sidebar/callout boxes: pull their words out BEFORE column-split
        # detection too, not just before line-clustering - a box's words
        # would otherwise pollute _detect_column_split's density counts in
        # its own x-range, same reasoning as excluding table words above.
        box_bboxes = _detect_box_regions(page.rects, table_bboxes, page_area)
        box_entries: list[tuple[float, list[tuple[str, float, float]]]] = []  # (top, lines)
        for box in box_bboxes:
            box_words = [w for w in words if _word_in_bbox(w, box)]
            if box_words:
                box_entries.append((box[1], _lines_in_region(box_words)))
        if box_bboxes:
            words = [w for w in words if not any(_word_in_bbox(w, b) for b in box_bboxes)]

        split = _detect_column_split(words, page.width) if words else None
        if split is not None and not _split_is_valid(words, split):
            split = None
        if split is None:
            regions = [words]
        else:
            regions = [[w for w in words if w["x0"] < split], [w for w in words if w["x0"] >= split]]

        page_lines: list[tuple[str, float, float]] = []
        for region_words in regions:
            page_lines.extend(_lines_in_region(region_words))

        # Insert tables and boxes at their approximate position without
        # disturbing the existing left-column-then-right-column ordering of
        # the main text lines.
        tops = [t for _, _, t in page_lines]
        for table_top, table_text in table_entries:
            pos = bisect.bisect_right(tops, table_top)
            page_lines.insert(pos, (table_text, -1.0, table_top))
            tops.insert(pos, table_top)
        for box_top, box_lines in box_entries:
            pos = bisect.bisect_right(tops, box_top)
            for offset, line in enumerate(box_lines):
                page_lines.insert(pos + offset, line)
                tops.insert(pos + offset, line[2])

        for text, size, _ in page_lines:
            lines.append((text, size, page_num))
    return lines


def parse_pdf(path: Path, *, source_id: str, url: str, known_date: str | None = None) -> ParsedDoc:
    with pdfplumber.open(path) as pdf:
        lines = _pdf_lines(pdf)

    if not lines:
        return ParsedDoc(source_id, path.name, None, known_date, url, [])

    body_size = Counter(round(size) for _, size, _ in lines if size > 0).most_common(1)[0][0]
    heading_floor = body_size * HEADING_RATIO

    first_page = min(p for _, _, p in lines)  # page 1 may have no extractable text (image cover, etc.)
    page1_lines = [l for l in lines if l[2] == first_page]
    title_size = max(size for _, size, _ in page1_lines)
    title = " ".join(text for text, size, _ in page1_lines if size == title_size)

    page1_text = " ".join(text for text, _, _ in page1_lines)
    # Precedence: a human-verified date (known_date) > WHO's own template pattern
    # > a plausible year in the filename > honestly unknown.
    date = known_date
    if date is None:
        page1_lower = page1_text.lower()
        if source_id == "who" and "reading" in page1_lower and "time" in page1_lower:
            date_match = _DATE_RE.search(page1_text)
            date = date_match.group(1) if date_match else None
    if date is None:
        year_match = _YEAR_IN_FILENAME_RE.search(path.stem)
        date = year_match.group(1) if year_match else None

    sections: list[tuple[str | None, str]] = []
    heading: str | None = title
    buf: list[str] = []
    for text, size, page_num in lines:
        if page_num == first_page and size == title_size:
            continue  # already used as the title, don't duplicate as a section
        if size >= heading_floor:
            if buf:
                sections.append((heading, _strip_running_footer(" ".join(buf))))
                buf = []
                heading = text
            else:
                # consecutive heading-sized line with no body text since the
                # last one - likely the same wrapped heading, not a new
                # section. Merge instead of overwriting, so nothing is lost.
                heading = f"{heading} {text}" if heading else text
        else:
            buf.append(text)
    if buf:
        sections.append((heading, _strip_running_footer(" ".join(buf))))

    return ParsedDoc(source_id, path.name, title, date, url, sections)


# ---------- HTML ----------

def parse_html(path: Path, *, source_id: str, url: str, known_date: str | None = None) -> ParsedDoc:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")

    title_tag = soup.find("h1") or soup.find("title")
    title = _clean_ws(title_tag.get_text(" ", strip=True)) if title_tag else None

    date = known_date
    if date is None:
        time_tag = soup.find("time", attrs={"datetime": True})
        date = time_tag["datetime"] if time_tag else None

    sections: list[tuple[str | None, str]] = []
    heading: str | None = title
    buf: list[str] = []
    body = soup.find("main") or soup.find("article") or soup.body or soup
    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if el.name in ("h1", "h2", "h3", "h4"):
            if buf:
                sections.append((heading, " ".join(buf)))
                buf = []
            heading = _clean_ws(el.get_text(" ", strip=True))
        else:
            text = _clean_ws(el.get_text(" ", strip=True))
            if text:
                buf.append(text)
    if buf:
        sections.append((heading, " ".join(buf)))

    return ParsedDoc(source_id, path.name, title, date, url, sections)


# ---------- MedlinePlus bulk XML ----------

def _clean_summary(raw_html: str) -> str:
    """full-summary is HTML-escaped markup - unescape, then strip tags while
    keeping paragraph/list-item boundaries as line breaks."""
    unescaped = html.unescape(raw_html)
    soup = BeautifulSoup(unescaped, "lxml")
    parts = [_clean_ws(t) for el in soup.find_all(["p", "li"]) if (t := el.get_text(" ", strip=True))]
    return "\n".join(parts) if parts else _clean_ws(soup.get_text(" ", strip=True))


def parse_medlineplus_xml(path: Path, *, source_id: str) -> list[ParsedDoc]:
    docs: list[ParsedDoc] = []
    for _, topic in etree.iterparse(str(path), tag="health-topic"):
        if topic.get("language") != "English":
            topic.clear()
            continue
        title = topic.get("title")
        summary_el = topic.find("full-summary")
        text = _clean_summary(summary_el.text or "") if summary_el is not None else ""
        docs.append(ParsedDoc(
            source_id=source_id,
            doc_id=topic.get("id"),
            title=title,
            date=topic.get("date-created"),
            url=topic.get("url"),
            sections=[(title, text)] if text else [],
        ))
        topic.clear()
    return docs


# ---------- dispatcher ----------

def parse_source(source_id: str) -> list[ParsedDoc]:
    folder = RAW / source_id
    log_path = folder / "_fetch_log.json"
    if not log_path.exists():
        return []
    log = json.loads(log_path.read_text(encoding="utf-8"))

    docs: list[ParsedDoc] = []
    for entry in log:
        path = folder / entry["file"]
        if not path.exists():
            continue
        ext = path.suffix.lower()
        url = entry.get("url") or ""
        known_date = entry.get("date") or None
        try:
            if ext == ".pdf":
                docs.append(parse_pdf(path, source_id=source_id, url=url, known_date=known_date))
            elif ext in (".html", ".htm"):
                docs.append(parse_html(path, source_id=source_id, url=url, known_date=known_date))
            elif ext == ".xml":
                docs.extend(parse_medlineplus_xml(path, source_id=source_id))
            # .zip and other containers: already extracted, nothing to parse directly
        except Exception as e:
            print(f"  skipped {entry['file']} ({type(e).__name__}: {e})")
    return docs
