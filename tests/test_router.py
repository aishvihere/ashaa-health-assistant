"""Real integration tests for the top-level router - calls the actual
OpenAI API (via input_guard/knowledge_graph/lab_agent), no mocks, same
reasoning as the rest of this suite.
"""
import io

import pytest
from PIL import Image, ImageDraw

from src.agents.lab_agent import LabReportResult
from src.agents.router import handle_request

pytestmark = pytest.mark.integration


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


def test_text_only_non_emergency_routes_to_knowledge():
    routed = handle_request(query="what should I feed a 6 month old infant")
    assert routed["kind"] == "knowledge"
    assert routed["result"]["retrieved"]


def test_text_only_emergency_routes_to_emergency_response():
    routed = handle_request(query="I have crushing chest pain and can't breathe")
    assert routed["kind"] == "emergency"


def test_file_only_routes_to_lab_report():
    image = _render_report_image(["LAB REPORT", "Hemoglobin: 9.5 g/dL (Ref 13.0-17.0) LOW"])
    routed = handle_request(file=(_image_bytes(image), "report.png"))
    assert routed["kind"] == "lab_report"
    assert isinstance(routed["result"], LabReportResult)


def test_file_with_non_emergency_caption_still_processes_the_file():
    image = _render_report_image(["LAB REPORT", "Hemoglobin: 9.5 g/dL (Ref 13.0-17.0) LOW"])
    routed = handle_request(
        query="here is my mother's report, can you explain it",
        file=(_image_bytes(image), "report.png"),
    )
    assert routed["kind"] == "lab_report"


def test_file_with_emergency_caption_skips_the_file():
    image = _render_report_image(["LAB REPORT", "Hemoglobin: 9.5 g/dL (Ref 13.0-17.0) LOW"])
    routed = handle_request(
        query="I have crushing chest pain and can't breathe, also here is my report",
        file=(_image_bytes(image), "report.png"),
    )
    assert routed["kind"] == "emergency"
    assert not isinstance(routed["result"], LabReportResult)


def test_neither_query_nor_file_raises():
    with pytest.raises(ValueError):
        handle_request()


def test_tool_call_pauses_for_confirmation_then_resumes_with_approval():
    # The actual point of promoting HITL to the router: a calculator call
    # never executes in one shot - it pauses with the exact proposed
    # arguments, and only resumes once the caller confirms them.
    routed = handle_request(query="I'm a 30 year old male, 180 cm tall, weigh 75 kg, and have a "
                                   "sedentary lifestyle. What's my TDEE?")
    assert routed["kind"] == "awaiting_confirmation"
    proposal = routed["result"]
    assert proposal["tool_name"] == "calculate_bmr_tdee"
    assert proposal["proposed_args"]["age_years"] == 30
    assert proposal["proposed_args"]["weight_kg"] == 75

    resumed = handle_request(thread_id=proposal["thread_id"], confirm={"approved_args": proposal["proposed_args"]})
    assert resumed["kind"] == "knowledge"
    assert "2076" in resumed["result"]["answer"]


def test_tool_call_confirmation_can_correct_not_just_approve():
    # The confirmation step isn't just a yes/no gate - the caller can
    # resume with different values than what was proposed, exactly the
    # "catch and fix a wrong assumption" behavior this exists for.
    routed = handle_request(query="I'm a 30 year old male, 180 cm tall, weigh 75 kg, and have a "
                                   "sedentary lifestyle. What's my TDEE?")
    proposal = routed["result"]
    corrected_args = {**proposal["proposed_args"], "activity_level": "very_active"}

    resumed = handle_request(thread_id=proposal["thread_id"], confirm={"approved_args": corrected_args})
    assert resumed["kind"] == "knowledge"
    # BMR 1730 * very_active (1.725) = 2984.2 - guaranteed to appear via the
    # deterministic "Computed values" block (see knowledge_agent_hitl's
    # _format_tool_result), not just the model's free-text prose, which
    # testing found unreliable at transcribing this number on its own.
    assert "2984" in resumed["result"]["answer"]
    # the tool actually ran with the CORRECTED value (checked on the executed result; tool_messages is cleared at the
    # end of every turn so one calculator turn cannot leak into the next turn on the same thread)
    executed = resumed["result"].get("tool_results", [])
    assert any(r.get("activity_level") == "very_active" for r in executed)
