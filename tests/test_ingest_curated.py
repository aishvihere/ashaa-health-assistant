"""Local-only tests (no API calls) for the curated-ingestion rules, the new
journal_articles source entry, and the no-reference-range prompt wording."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ingest_curated  # noqa: E402
from src.generation.prompts import SYSTEM_PROMPT  # noqa: E402
from src.ingestion.parsers import ParsedDoc, parse_source  # noqa: E402
from src.retrieval.retriever import _source_ids_by_tier  # noqa: E402

DOSING = re.compile(r"(^|[^A-Za-z])IU($|[^A-Za-z])|IU/|dose|dosing|bolus|loading", re.I)


def _doc(sections):
    return ParsedDoc(source_id="journal_articles", doc_id="x.html", title="t", date="2025", url="u", sections=sections)


def test_rules_drop_dosing_but_keep_cutoffs_and_units():
    doc = _doc([
        ("Recommendations", "Recommendation 1: Deficiency is <20 ng/mL (50 nmol/L). "
                            "Recommendation 5: Give cholecalciferol 60,000 IU once a week. "
                            "Recommendation 11: A daily dosing regimen is safe. The lower normal is about 13.5 ng/mL."),
        ("Extra", "Unrelated text. Serum 25(OH) D >150 ng/mL (375 nmol/L) are regarded as toxic. Take 10,000 IU daily."),
    ])
    rules = {"keep_sections": ["Recommendations"], "drop_recommendations": [5],
             "drop_first_sentence_of_recommendations": [11],
             "drop_sentences_matching": "(^|[^A-Za-z])IU($|[^A-Za-z])|dosing|dose",
             "include_sentences_from": {"Extra": "regarded as toxic"}}
    out = ingest_curated._apply_rules(doc, rules)
    text = " ".join(t for _, t in out.sections)
    assert "<20 ng/mL (50 nmol/L)" in text
    assert "13.5 ng/mL" in text
    assert ">150 ng/mL (375 nmol/L) are regarded as toxic" in text
    assert "60,000" not in text and "10,000" not in text and "dosing" not in text
    assert "Unrelated text" not in text


def test_sections_not_listed_are_not_ingested():
    out = ingest_curated._apply_rules(_doc([("References", "1. Someone et al.")]), {"keep_sections": ["Abstract"]})
    assert out.sections == []


def test_real_article_curation_has_no_dosing_and_keeps_the_conversion_factor():
    rules_path = ROOT / "data" / "raw" / "journal_articles" / "_ingest_rules.json"
    if not rules_path.exists():
        pytest.skip("journal_articles not downloaded")
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    doc = next(d for d in parse_source("journal_articles") if d.doc_id in rules)
    curated = ingest_curated._apply_rules(doc, rules[doc.doc_id])
    text = " ".join(t for _, t in curated.sections)
    assert not DOSING.search(text)
    assert "1 ng/mL = 2.5 nmol/L" in text
    assert "<20 ng/mL (50 nmol/L)" in text
    assert ">150 ng/mL (375 nmol/L)" in text


def test_journal_articles_source_is_tier_2_and_licence_reviewed():
    sources = {s["id"]: s for s in json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))}
    s = sources["journal_articles"]
    assert s["name"] == "Journal and articles"
    assert s["tier"] == 2 and s["license_reviewed"] is True and s["audience"] == "clinician"
    assert "journal_articles" in _source_ids_by_tier()[2]


def test_prompt_requires_lab_dependence_and_a_sourced_closing_note():
    assert "depends on the laboratory" in SYSTEM_PROMPT
    assert "printed on the report" in SYSTEM_PROMPT
    assert "General adult range per the sources provided:" in SYSTEM_PROMPT
    assert "add no note and do not supply one" in SYSTEM_PROMPT
