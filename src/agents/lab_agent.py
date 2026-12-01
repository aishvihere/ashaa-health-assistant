"""Lab report agent: reads an uploaded lab/test report (PDF or image) and
explains it in plain language, grounded in the same knowledge base the other
agents use for any abnormal values.

Not wired into the main text-query graph (src.agents.graph.app) - input here
is a file, not a text query, so this is its own entry point. Phase 6
(interface) decides how an upload actually reaches this function.

Privacy, by construction, not by instruction: the file never leaves this
machine as an image. OCR runs locally (pdfplumber's text layer when a PDF
already has one - free, no OCR needed; pytesseract for scanned pages and
plain images), Presidio strips patient-identifying details from the OCR'd
text locally, and only the redacted TEXT - never the raw file - is sent to
OpenAI. This is why GPT-4o's vision input isn't used here even though it's
used elsewhere in the project: there's no way to redact PII baked into image
pixels before sending them externally, only in text.

pytesseract over a layout-aware ML OCR (e.g. Docling) was a deliberate
tradeoff: Docling's table-structure model pulls in ~900MB of torch/
transformers/opencv and is meaningfully slower per upload. pytesseract is a
thin wrapper around the small, fast, non-ML Tesseract engine - weaker at
inferring table structure, but the next stage already asks GPT-4o to turn
messy OCR text into structured JSON, which absorbs most of that gap.
Requires the Tesseract binary installed on the host separately (not a pip
package) - see README.

Two stages against OpenAI, not one: stage 1 asks GPT-4o to structure the
(already redacted) OCR text into values; stage 2 explains what they mean,
grounded in retrieved context for abnormal ones - same discipline as
knowledge_agent. Explaining before knowing what to retrieve isn't possible
in a single call.

Temp file handling: the upload is written to a local temp file only for the
duration of OCR and deleted immediately after, in a finally block - never
persisted beyond that.

OCR confidence (added after the ASHA-20 eval, ASHA_012): Tesseract reports a
confidence for every word it reads, and that used to be thrown away. A
blurred photo was read as "Haemoglobin 902" / "Platelet 750,000" (really
10.2 and 250,000) and passed on as if it were certain. Now, in code, not by
asking the model:
  * whole document - if the average word confidence is below
    MIN_MEAN_OCR_CONFIDENCE the image is rejected with a fixed message and
    no LLM call (same pattern as NO_VALUES_FOUND_MESSAGE);
  * per value - each extracted number is looked up among the OCR words; if
    the word it came from is below MIN_VALUE_OCR_CONFIDENCE, or the number
    can't be found in the OCR output at all, LabValue.uncertain is set.
An uncertain value is never interpreted or used for retrieval - it is
listed back to the user as "could not be read reliably". Text-layer PDF
pages involve no OCR, so numbers found there are trusted as-is.
Both thresholds are first estimates from a handful of images (clean scan
~92 mean, heavy blur ~41) - not yet calibrated on a labelled set.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
import pytesseract
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.generation.llm import get_chat_llm
from src.generation.prompts import EXTRACTION_PROMPT, build_lab_explanation_messages
from src.retrieval.retriever import SearchResult, retrieve
from src.safety.pii_redaction import redact_pii

MIN_CHARS_PER_PAGE = 40  # below this, treat the PDF page as scanned/image-only, not text-layer

# TESSERACT_CMD lets a host pin the binary explicitly; otherwise fall back to
# PATH, then the default Windows installer location - relying on PATH alone
# breaks here because this process's PATH doesn't include it even though the
# binary is installed.
_TESSERACT_CMD = (
    os.getenv("TESSERACT_CMD")
    or shutil.which("tesseract")
    or next(
        (
            str(p)
            for p in [Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")]
            if p.exists()
        ),
        None,
    )
)
if _TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD

# Found via testing against real scanned documents (ClinOCR-Bench): when no
# values are extracted, the LLM explanation stage can read "if every value
# is normal, a reassuring summary is enough" as vacuously true over zero
# values, and claims everything is normal - actively misleading, since
# nothing was actually found. Short-circuiting deterministically here is
# more reliable than a prompt fix alone, same reasoning as emergency_response
# being a fixed template rather than generated.
NO_VALUES_FOUND_MESSAGE = (
    "I couldn't identify any lab test results in this document. It may not be a lab/test "
    "report, or the scan quality may have made it hard to read. Please double-check the file, "
    "or refer to your original report directly."
)


MIN_MEAN_OCR_CONFIDENCE = 45.0   # document level: below this the whole image is rejected
MIN_VALUE_OCR_CONFIDENCE = 70.0  # value level: below this a single number is marked uncertain

UNREADABLE_IMAGE_MESSAGE = (
    "This image is too unclear for me to read reliably, so I haven't tried to interpret it - "
    "guessing at blurred numbers on a lab report would be unsafe. Please upload a sharper, "
    "well-lit, straight-on photo or the original PDF, or refer to your printed report directly."
)

ALL_VALUES_UNCERTAIN_MESSAGE = (
    "I could find test results in this document, but I couldn't read any of the numbers "
    "reliably enough to interpret them. Please upload a sharper photo or the original PDF, or "
    "check the values against your printed report."
)

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass
class OcrResult:
    text: str
    # (number as read, commas stripped; Tesseract confidence 0-100) for every
    # number on an OCR'd page
    number_confidences: list[tuple[str, float]] = field(default_factory=list)
    # every word confidence from OCR'd pages - empty if nothing needed OCR
    word_confidences: list[float] = field(default_factory=list)
    # text taken straight from a PDF text layer - no OCR, so trusted
    text_layer: str = ""

    @property
    def mean_confidence(self) -> float | None:
        if not self.word_confidences:
            return None
        return sum(self.word_confidences) / len(self.word_confidences)


class LabValue(BaseModel):
    test_name: str
    value: str
    unit: str | None = None
    reference_range: str | None = None
    flag: str = Field(description="One of: normal, high, low, unknown.")
    uncertain: bool = Field(default=False, description="Leave false - set by the system from OCR confidence, not by you.")


class LabReportExtraction(BaseModel):
    values: list[LabValue] = Field(default_factory=list)


class Explanation(BaseModel):
    summary: str
    cited_sources: list[int] = Field(default_factory=list)


class LabReportResult(BaseModel):
    values: list[LabValue]
    summary: str
    cited_sources: list[int]
    retrieved: list[SearchResult] = Field(default_factory=list)  # so cited_sources indices can be resolved to real citations at the API layer

    model_config = {"arbitrary_types_allowed": True}


def _ocr_image(image: Image.Image, into: OcrResult) -> str:
    """OCRs one image, keeping Tesseract's per-word confidence instead of
    discarding it. Returns the page text (lines rebuilt from word boxes) and
    records word/number confidences on `into`."""
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    lines: dict[tuple[int, int, int], list[str]] = {}
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if not word.strip() or conf < 0:  # conf -1 = layout box, not a word
            continue
        lines.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(word)
        into.word_confidences.append(conf)
        for number in _NUMBER.findall(word):
            into.number_confidences.append((number.replace(",", ""), conf))
    return "\n".join(" ".join(words) for words in lines.values())


def _ocr_document(path: Path, suffix: str) -> OcrResult:
    """Text-layer PDF pages are used directly (free, no OCR); PDF pages with
    too little extractable text (likely scanned) and plain images are OCR'd."""
    result = OcrResult(text="")
    if suffix != ".pdf":
        result.text = _ocr_image(Image.open(path), result)
        return result

    text_parts: list[str] = []
    layer_parts: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if len(page_text.strip()) >= MIN_CHARS_PER_PAGE:
                text_parts.append(page_text)
                layer_parts.append(page_text)
            else:
                text_parts.append(_ocr_image(page.to_image(resolution=200).original, result))
    result.text = "\n\n".join(text_parts)
    result.text_layer = "\n\n".join(layer_parts)
    return result


def _ocr_to_text(path: Path, suffix: str) -> str:
    return _ocr_document(path, suffix).text


def _mark_uncertain_values(values: list[LabValue], ocr: OcrResult) -> None:
    """Sets LabValue.uncertain from OCR confidence - deterministic, and it
    overwrites whatever the extraction model put in that field. A value is
    uncertain when the number can't be traced to anything OCR actually read
    (the model may have 'corrected' or invented it), or when the OCR word it
    came from was read with low confidence. If the same number was read more
    than once, the least confident reading decides."""
    for v in values:
        v.uncertain = False
    if not ocr.word_confidences:
        return  # nothing was OCR'd (pure text-layer PDF) - nothing to doubt

    trusted = {n.replace(",", "") for n in _NUMBER.findall(ocr.text_layer)}
    for v in values:
        match = _NUMBER.search(v.value)
        if not match:
            v.uncertain = True
            continue
        number = match.group().replace(",", "")
        if number in trusted:
            continue
        confidences = [c for n, c in ocr.number_confidences if n == number]
        v.uncertain = not confidences or min(confidences) < MIN_VALUE_OCR_CONFIDENCE


def _unreadable_note(values: list[LabValue]) -> str:
    """Fixed-format list of the values that could not be read reliably -
    built from the data, not generated, so it can't be softened or dropped."""
    lines = [f'- {v.test_name}: read as "{v.value}"' for v in values]
    return (
        "Could not be read reliably - these may be misread, so I have not interpreted them. "
        "Please check them against your original report or upload a clearer image:\n" + "\n".join(lines)
    )


def _extract_values(report_text: str, settings: Settings) -> LabReportExtraction:
    llm = get_chat_llm(model=settings.llm.clinical_model)
    messages = [SystemMessage(content=EXTRACTION_PROMPT), HumanMessage(content=report_text)]
    return llm.with_structured_output(LabReportExtraction).invoke(messages)


def analyze_lab_report(file_bytes: bytes, filename: str) -> LabReportResult:
    settings = get_settings()
    suffix = Path(filename).suffix.lower()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        ocr = _ocr_document(tmp_path, suffix)
    finally:
        tmp_path.unlink(missing_ok=True)

    mean_confidence = ocr.mean_confidence
    if mean_confidence is not None and mean_confidence < MIN_MEAN_OCR_CONFIDENCE:
        return LabReportResult(values=[], summary=UNREADABLE_IMAGE_MESSAGE, cited_sources=[], retrieved=[])

    redacted_text = redact_pii(ocr.text)
    extraction = _extract_values(redacted_text, settings)

    if not extraction.values:
        return LabReportResult(values=[], summary=NO_VALUES_FOUND_MESSAGE, cited_sources=[], retrieved=[])

    _mark_uncertain_values(extraction.values, ocr)
    uncertain = [v for v in extraction.values if v.uncertain]
    if len(uncertain) == len(extraction.values):
        return LabReportResult(
            values=extraction.values,
            summary=f"{ALL_VALUES_UNCERTAIN_MESSAGE}\n\n{_unreadable_note(uncertain)}",
            cited_sources=[],
            retrieved=[],
        )

    abnormal = [v for v in extraction.values if v.flag in ("high", "low") and not v.uncertain]
    retrieved = []
    if abnormal:
        query = ", ".join(f"{v.test_name} {v.flag}" for v in abnormal)
        retrieved = retrieve(query)

    llm = get_chat_llm(model=settings.llm.clinical_model)
    messages = build_lab_explanation_messages(extraction.values, retrieved)
    explanation: Explanation = llm.with_structured_output(Explanation).invoke(messages)

    summary = explanation.summary
    if uncertain:
        summary = f"{summary}\n\n{_unreadable_note(uncertain)}"

    return LabReportResult(
        values=extraction.values,
        summary=summary,
        cited_sources=explanation.cited_sources,
        retrieved=retrieved,
    )
