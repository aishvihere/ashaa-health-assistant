"""Local PII redaction for uploaded lab reports - runs entirely on-machine,
on the OCR'd text, before anything is sent to the OpenAI API. Presidio
(spaCy NER + its built-in recognizers) handles names/phone numbers/
addresses/emails; a custom pattern recognizer covers India's ABHA health ID
(14 digits, optionally dash-grouped), which Presidio has no built-in
recognizer for.

Found via adversarial testing: the small spaCy model (en_core_web_sm, kept
small deliberately - see below) misreads common lab test names as PERSON
entities - "Hemoglobin" was redacted to "<PERSON>", corrupting that test's
name in the output. Safe direction of error (over-redaction, not a PII
leak), but it breaks the data. MEDICAL_TERM_ALLOWLIST exempts known lab/
panel terms from redaction regardless of which entity type Presidio
assigned them. This is an exact, case-insensitive match - it won't catch
an OCR-mangled variant of a listed term, which is a known limitation of
the pragmatic fix over a fuzzy one.

Found via the ASHA-20 eval (ASHA_011B): the allowlist alone was not enough.
On a clean CBC image spaCy tagged "Range
Haemoglobin 10.2" - a header
word, a British-spelt test name AND the result itself - as one PERSON span,
and the whole row's value was replaced by "<PERSON>" before extraction ever
saw it. Two changes close that class of bug rather than that one spelling:
  * NER spans (PERSON / LOCATION) are now redacted letter-run by letter-run,
    not as a block. Digits and punctuation inside such a span are never
    touched, so a test VALUE can no longer be deleted by a name match, and
    an allowlisted term inside a larger span survives.
  * British/variant spellings, units and report-layout words were added to
    the allowlist.
Pattern-based entities (phone, email, ABHA ID) are still redacted whole -
those are the ones that are legitimately made of digits.
Residual tradeoff: a number sitting inside a name/address span (a house
number, a PIN code) is now left in place; the alphabetic parts around it
are still redacted, and a bare number is not identifying on its own.
"""
from __future__ import annotations

import re
import string

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

_ABHA_PATTERN = Pattern(name="abha_id_pattern", regex=r"\b\d{2}-?\d{4}-?\d{4}-?\d{4}\b", score=0.85)
_ABHA_RECOGNIZER = PatternRecognizer(supported_entity="ABHA_ID", patterns=[_ABHA_PATTERN])

# Explicitly pinned to the small spaCy model (~13MB) - Presidio's default is
# en_core_web_lg (~560MB), which this project deliberately avoids for space.
_nlp_engine = NlpEngineProvider(nlp_configuration={
    "nlp_engine_name": "spacy",
    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
}).create_engine()

_analyzer = AnalyzerEngine(nlp_engine=_nlp_engine, supported_languages=["en"])
_analyzer.registry.add_recognizer(_ABHA_RECOGNIZER)
_anonymizer = AnonymizerEngine()

ENTITIES = ["PERSON", "PHONE_NUMBER", "LOCATION", "EMAIL_ADDRESS", "ABHA_ID"]

MEDICAL_TERM_ALLOWLIST = {
    "hemoglobin", "hematocrit", "glucose", "creatinine", "cholesterol",
    "platelet", "platelets", "albumin", "bilirubin", "potassium", "sodium",
    "calcium", "chloride", "protein", "globulin", "phosphatase",
    "triglycerides", "lymphocyte", "lymphocytes", "neutrophil", "neutrophils",
    "eosinophil", "eosinophils", "basophil", "basophils", "monocyte", "monocytes",
    "leukocyte", "leukocytes", "erythrocyte", "erythrocytes", "ferritin",
    "cortisol", "insulin", "amylase", "lipase", "troponin", "urea",
    "bun", "egfr", "ast", "alt", "sgot", "sgpt", "hba1c", "tsh", "wbc", "rbc",
    "hgb", "hct", "mcv", "mch", "mchc", "esr", "crp", "ldl", "hdl", "vldl",
    # British / variant spellings - Indian lab reports mostly use these
    "haemoglobin", "haematocrit", "haemogram", "leucocyte", "leucocytes",
    "oestradiol", "oestrogen", "haem", "hb", "pcv", "tlc", "dlc", "rdw", "mpv",
    "plt", "fbs", "ppbs", "rbs", "t3", "t4", "ft3", "ft4", "vitamin", "thyroid",
    "ferritin", "transferrin", "iron", "folate", "uric", "acid", "lipid",
    # units - a unit swallowed into a name span must survive too
    "g", "mg", "mcg", "ug", "ng", "pg", "kg", "l", "dl", "ml", "ul", "mcl", "fl",
    "iu", "miu", "uiu", "u", "mmol", "umol", "nmol", "pmol", "meq", "mm", "hr",
    "cumm", "cmm", "cells", "million", "millions", "lakh", "lakhs", "thousand",
    # report-layout words spaCy tends to pull into a neighbouring span
    "test", "tests", "result", "results", "unit", "units", "reference", "range",
    "ranges", "ref", "count", "total", "normal", "low", "high", "value", "values",
    "blood", "serum", "plasma", "complete", "report", "interval", "biological",
}

# Entity types that come from the NER model (free-text guesses) as opposed to
# a deterministic pattern - only these get the letter-run treatment.
_NER_ENTITIES = {"PERSON", "LOCATION"}
_LETTER_RUN = re.compile(r"[^\W\d_]+")


def _is_allowlisted_medical_term(matched_text: str) -> bool:
    return matched_text.strip().strip(string.punctuation).lower() in MEDICAL_TERM_ALLOWLIST


def _letter_runs_to_redact(text: str, result: RecognizerResult) -> list[RecognizerResult]:
    """Breaks one NER span into the alphabetic runs that should actually be
    masked - every digit and punctuation mark in the span is left alone, and
    so is any run that is a known medical/unit/layout term."""
    return [
        RecognizerResult(entity_type=result.entity_type, start=m.start(), end=m.end(), score=result.score)
        for m in _LETTER_RUN.finditer(text, result.start, result.end)
        if m.group().lower() not in MEDICAL_TERM_ALLOWLIST
    ]


def redact_pii(text: str) -> str:
    """Masks patient-identifying details (name, phone, address, email, ABHA
    ID) in extracted report text. Test values/units/ranges aren't entity
    types Presidio recognizes, so they pass through untouched - except
    when a test NAME gets misread as PII, which the allowlist above guards
    against."""
    if not text.strip():
        return text
    results = _analyzer.analyze(text=text, entities=ENTITIES, language="en")
    filtered: list[RecognizerResult] = []
    for r in results:
        if _is_allowlisted_medical_term(text[r.start:r.end]):
            continue
        if r.entity_type in _NER_ENTITIES:
            filtered.extend(_letter_runs_to_redact(text, r))
        else:
            filtered.append(r)
    results = filtered
    return _anonymizer.anonymize(text=text, analyzer_results=results).text
