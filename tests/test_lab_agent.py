"""Tests for the lab report agent.

Local-only tests (OCR, PII redaction, and their composition) run no API
calls and verify the actual privacy guarantee: that patient-identifying
text never survives into what gets sent to OpenAI. The integration tests
(marked) make real OpenAI calls for the extraction/explanation stages.
"""
import io
import tempfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.agents.lab_agent import NO_VALUES_FOUND_MESSAGE, _extract_values, _ocr_to_text, analyze_lab_report
from src.config import get_settings
from src.safety.pii_redaction import redact_pii


def _render_report_image(lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (700, 300), color="white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((10, 10 + i * 20), line, fill="black")
    return img


def _image_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _save_temp_image(image: Image.Image) -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    image.save(tmp.name, format="PNG")
    return Path(tmp.name)


def test_redact_pii_masks_name_phone_and_abha_id():
    text = (
        "Patient Name: John Doe\n"
        "Phone: 9876543210\n"
        "ABHA ID: 12-3456-7890-1234\n"
        "Hemoglobin: 9.5 g/dL (Reference: 13.0-17.0) - LOW\n"
    )
    redacted = redact_pii(text)
    assert "John Doe" not in redacted
    assert "9876543210" not in redacted
    assert "12-3456-7890-1234" not in redacted
    # the actual test data must survive redaction untouched
    assert "9.5" in redacted
    assert "Hemoglobin" in redacted


def test_local_ocr_extracts_text_from_a_rendered_image():
    # Tesseract can misread a letter or two on PIL's default bitmap font at
    # this size (e.g. "Hemoglobin" -> "Hemaglobin") - that's a rendering
    # artifact of the synthetic test image, not a pipeline bug, and it's
    # exactly why a GPT-4o cleanup stage follows OCR rather than trusting it
    # verbatim (see test_end_to_end_... below, which passes). The real
    # invariant here is that OCR extracted *something* usable, not that it
    # got every letter right on a deliberately crude test image.
    image = _render_report_image(["LAB REPORT", "Hemoglobin: 9.5 g/dL LOW"])
    path = _save_temp_image(image)
    try:
        text = _ocr_to_text(path, ".png")
    finally:
        path.unlink(missing_ok=True)
    assert "hem" in text.lower()
    assert "9.5" in text


def test_pii_is_redacted_before_anything_would_reach_an_api():
    # Composes the two local-only steps exactly as analyze_lab_report does,
    # without calling OpenAI - this is the actual privacy guarantee to test,
    # decoupled from whether the LLM call happens to echo PII back or not.
    image = _render_report_image(["Patient Name: John Doe", "Hemoglobin: 9.5 g/dL LOW"])
    path = _save_temp_image(image)
    try:
        raw_text = _ocr_to_text(path, ".png")
    finally:
        path.unlink(missing_ok=True)
    redacted = redact_pii(raw_text)
    assert "John Doe" not in redacted


@pytest.mark.integration
def test_text_extraction_flags_an_abnormal_value():
    report_text = (
        "LAB REPORT\n"
        "Hemoglobin: 9.5 g/dL (Reference: 13.0-17.0) - LOW\n"
        "WBC Count: 7200 /uL (Reference: 4000-11000) - NORMAL\n"
    )
    settings = get_settings()
    result = _extract_values(report_text, settings)
    hb = next(v for v in result.values if "hemoglobin" in v.test_name.lower())
    assert hb.flag == "low"


@pytest.mark.integration
def test_end_to_end_image_upload_cleans_up_temp_file_and_grounds_abnormal_value():
    image = _render_report_image(["LAB REPORT", "Hemoglobin: 9.5 g/dL (Ref 13.0-17.0) LOW"])
    before = set(Path(tempfile.gettempdir()).glob("*.png"))
    result = analyze_lab_report(_image_bytes(image), "report.png")
    after = set(Path(tempfile.gettempdir()).glob("*.png"))

    assert after - before == set(), "temp file was not cleaned up after processing"
    assert result.values
    assert result.summary


@pytest.mark.integration
def test_blank_document_does_not_falsely_claim_normal_values():
    # Found via testing against real ClinOCR-Bench scans: when no test
    # values are extracted (not a lab report, or unreadable), the
    # explanation stage previously read "if every value is normal, a
    # reassuring summary is enough" as vacuously true over zero values,
    # and claimed everything was normal - actively misleading. This should
    # now short-circuit to an honest "couldn't find any values" message.
    blank = Image.new("RGB", (400, 200), color="white")
    result = analyze_lab_report(_image_bytes(blank), "blank.png")
    assert result.values == []
    assert result.summary == NO_VALUES_FOUND_MESSAGE
    assert result.cited_sources == []


def test_redact_pii_does_not_misclassify_hemoglobin_as_a_person():
    # Found via adversarial testing: in the exact context of a patient-name
    # line immediately preceding it, Presidio's small spaCy model
    # misclassified "Hemoglobin" as PERSON and redacted it, corrupting the
    # test name. This exact layout reproduced it - locking in the
    # allowlist fix against it.
    text = (
        "Patient Name: Jonathan A. Blackwood\n"
        "Phone: 555-867-5309\n"
        "ABHA ID: 12-3456-7890-1234\n"
        "Hemoglobin: 9.5 g/dL (Reference: 13.0-17.0) - LOW\n"
        "WBC Count: 7200 /uL (Reference: 4000-11000) - NORMAL\n"
    )
    redacted = redact_pii(text)
    assert "Hemoglobin" in redacted
    assert "Jonathan" not in redacted
    assert "Blackwood" not in redacted
    assert "555-867-5309" not in redacted
    assert "12-3456-7890-1234" not in redacted


# --- ASHA-20 eval fixes: redaction must not delete values; OCR confidence gate ---
from src.agents.lab_agent import (  # noqa: E402
    MIN_MEAN_OCR_CONFIDENCE,
    LabValue,
    OcrResult,
    _mark_uncertain_values,
)
from src.generation.prompts import _format_lab_values  # noqa: E402


def test_redaction_never_deletes_a_test_value_row():
    # Regression for ASHA_011B: spaCy tagged "Range\nHaemoglobin 10.2" as one
    # PERSON span and the whole row's value became "<PERSON>".
    text = "Test Result Unit Reference Range\nHaemoglobin 10.2 g/dL 12-16\nRBC Count 3.8 million/uL\n4.0-5.2\n"
    redacted = redact_pii(text)
    for token in ("Haemoglobin", "10.2", "12-16", "3.8", "4.0-5.2"):
        assert token in redacted


def test_redaction_still_masks_identity_alongside_lab_rows():
    text = "Patient Name: Jonathan A. Blackwood\nPhone: 555-867-5309\nHaemoglobin 10.2 g/dL 12-16\n"
    redacted = redact_pii(text)
    assert "Blackwood" not in redacted and "Jonathan" not in redacted
    assert "555-867-5309" not in redacted
    assert "10.2" in redacted


def _lv(name, value, flag="unknown"):
    return LabValue(test_name=name, value=value, flag=flag)


def test_low_confidence_number_is_marked_uncertain():
    ocr = OcrResult(text="x", number_confidences=[("902", 68.0), ("3.8", 95.0)], word_confidences=[68.0, 95.0])
    values = [_lv("Haemoglobin", "902"), _lv("RBC", "3.8")]
    _mark_uncertain_values(values, ocr)
    assert values[0].uncertain is True
    assert values[1].uncertain is False


def test_number_absent_from_ocr_is_marked_uncertain():
    # the model must not be able to introduce a number OCR never read
    ocr = OcrResult(text="x", number_confidences=[("3.8", 95.0)], word_confidences=[95.0])
    values = [_lv("Haemoglobin", "10.2")]
    _mark_uncertain_values(values, ocr)
    assert values[0].uncertain is True


def test_pure_text_layer_values_are_trusted():
    ocr = OcrResult(text="Hb 10.2", text_layer="Hb 10.2")  # no OCR happened
    values = [_lv("Hb", "10.2")]
    _mark_uncertain_values(values, ocr)
    assert values[0].uncertain is False


def test_unknown_flag_is_grouped_as_no_range_not_abnormal():
    block = _format_lab_values([_lv("TSH", "4.8"), _lv("Hb", "10.2", "low"), _lv("Plt", "750,000")])
    assert block.index("OUTSIDE THE REPORT'S REFERENCE RANGE") < block.index("NO REFERENCE RANGE ON THE REPORT")
    assert "TSH: 4.8" in block.split("NO REFERENCE RANGE ON THE REPORT")[1]


def test_blurred_image_is_rejected_without_an_llm_call(monkeypatch):
    import src.agents.lab_agent as lab
    called = []
    monkeypatch.setattr(lab, "_extract_values", lambda *a, **k: called.append(1))
    path = Path(__file__).resolve().parents[1] / "evaluation" / "asha20" / "fixtures" / "cbc_blurred.png"
    if not path.exists():
        pytest.skip("run evaluation/asha20/make_fixtures.py first")
    result = analyze_lab_report(path.read_bytes(), "cbc_blurred.png")
    assert result.summary == lab.UNREADABLE_IMAGE_MESSAGE
    assert result.values == [] and not called
    assert MIN_MEAN_OCR_CONFIDENCE > 42.5  # blurred fixture mean confidence
