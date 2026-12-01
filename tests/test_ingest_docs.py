"""Local-only tests for the dosing filter used when ingesting clinician-facing documents."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ingest_docs  # noqa: E402


def test_drug_dose_table_chunk_is_dose_heavy():
    text = "ARB Losartan 50-100 mg OD. Telmisartan 40-80 mg OD. Carvedilol 12.5-50 mg OD or BD."
    assert ingest_docs.dose_heavy(text, 3)


def test_regimen_with_daily_frequency_words_is_dose_heavy():
    assert ingest_docs.dose_heavy("Give 5 mg/kg once daily for 7 days; repeat 2 g twice daily.", 3)


def test_nutrient_requirement_prose_is_not_dose_heavy():
    assert not ingest_docs.dose_heavy("The RDA for iron is 19 mg per day for adult women.", 3)


def test_plain_advice_is_not_dose_heavy():
    assert not ingest_docs.dose_heavy("Reduce salt intake, exercise regularly and monitor blood pressure at home.", 3)


def test_threshold_is_respected():
    text = "Take 50 mg OD."
    assert ingest_docs.dose_heavy(text, 2) and not ingest_docs.dose_heavy(text, 3)
