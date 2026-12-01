"""Regression tests for the PDF parsing fixes found via retrieval-quality
testing: ICMR's water-intake guideline (data/raw/icmr/DGI_2024.pdf, page
106) was retrievable only as scrambled/footer-polluted text before these
fixes. No mocks - these run against the actual source PDF already in the
repo, since the bug was specific to its real layout, not something a
synthetic fixture would reproduce faithfully.
"""
from __future__ import annotations

from pathlib import Path

import pdfplumber
import pytest

from src.ingestion.parsers import (
    RAW,
    _dedupe_words,
    _detect_column_split,
    _lines_in_region,
    _split_is_valid,
    _strip_running_footer,
)

ICMR_PDF = RAW / "icmr" / "DGI_2024.pdf"


def test_strip_running_footer_removes_standalone_footer():
    assert _strip_running_footer("ICMR-National Institute of Nutrition 124 Dietary Guidelines for Indians") == ""


def test_strip_running_footer_removes_inline_footer_without_losing_surrounding_text():
    text = ("Milk is especially useful for feeding infants ICMR-National Institute of "
            "Nutrition 89 Dietary Guidelines for Indians Milk is a good source of calcium")
    result = _strip_running_footer(text)
    assert "ICMR-National Institute" not in result
    assert "Milk is especially useful for feeding infants" in result
    assert "Milk is a good source of calcium" in result


@pytest.mark.skipif(not ICMR_PDF.exists(), reason="requires the real ICMR source PDF")
def test_full_icmr_chunking_produces_no_footer_only_chunks():
    # The footer sometimes spans two separate visual lines - neither line
    # matches _strip_running_footer's pattern alone, only the joined
    # section text does. This is why the strip also runs at the
    # joined-section level in parse_pdf, not just per-line in
    # _lines_in_region - this test catches a regression in that second
    # application specifically.
    from src.ingestion.chunker import chunk_source

    chunks = chunk_source("icmr")
    assert chunks, "expected real chunks from the ICMR source"
    footer_only = [
        c for c in chunks
        if "Institute of Nutrition" in c.text and "Dietary Guidelines for Indians" in c.text and len(c.text) < 100
    ]
    assert footer_only == []


@pytest.mark.skipif(not ICMR_PDF.exists(), reason="requires the real ICMR source PDF")
def test_water_guideline_page_now_splits_into_valid_two_column_regions():
    # Regression case: page 106's real column gutter is ~20pt, narrower
    # than the 30pt this originally required - the split was silently
    # rejected and the whole page came out as one scrambled region mixing
    # both columns' sentences. This is the exact query-relevant page the
    # bug was found on, not a representative stand-in for it.
    with pdfplumber.open(ICMR_PDF) as pdf:
        page = pdf.pages[105]
        words = _dedupe_words(page.extract_words(extra_attrs=["size"]))

    split = _detect_column_split(words, page.width)
    assert split is not None
    assert _split_is_valid(words, split)

    left = _lines_in_region([w for w in words if w["x0"] < split])
    full_sentence = next(
        (text for text, _, _ in left if "eight glasses" in text.lower()),
        None,
    )
    assert full_sentence is not None, "the clean 'eight glasses' phrase should appear in one column region, not split across both"
