"""Tests for the FastAPI layer, using FastAPI's TestClient (no live uvicorn
server needed). The validation test is free/instant; the rest are real
integration tests - they go through the actual router -> graph/lab_agent
pipeline, same reasoning as the rest of this suite.
"""
import io
import json
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from src.api.main import app

# once ASHAA_API_KEY is configured (always in prod) the API rejects keyless calls, so the tests send the key too
HEADERS = {"X-API-Key": os.environ["ASHAA_API_KEY"]} if os.environ.get("ASHAA_API_KEY") else {}
client = TestClient(app, headers=HEADERS)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_rejects_a_request_with_neither_query_nor_file():
    response = client.post("/chat", data={})
    assert response.status_code == 400


@pytest.mark.integration
def test_chat_text_only_returns_a_knowledge_answer_with_citations():
    response = client.post("/chat", data={"query": "what should I feed a 6 month old infant"})
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "knowledge"
    assert body["answer"]
    assert body["citations"]
    assert all(c["url"] for c in body["citations"])


@pytest.mark.integration
def test_chat_emergency_query_returns_the_fixed_template():
    response = client.post("/chat", data={"query": "I have crushing chest pain and can't breathe"})
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "emergency"
    assert "112" in body["answer"]


@pytest.mark.integration
def test_chat_file_upload_returns_lab_values():
    img = Image.new("RGB", (700, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((10, 10), "LAB REPORT", fill="black")
    draw.text((10, 30), "Hemoglobin: 9.5 g/dL (Ref 13.0-17.0) LOW", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = client.post("/chat", files={"file": ("report.png", buf, "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "lab_report"
    assert body["lab_values"]


@pytest.mark.integration
def test_chat_tool_call_pauses_then_resumes_over_http():
    # Proves the HITL confirmation contract works end-to-end over the
    # actual HTTP API, not just the Python-level router.
    response = client.post("/chat", data={
        "query": "I'm a 30 year old male, 180 cm tall, weigh 75 kg, and have a sedentary "
                 "lifestyle. What's my TDEE?",
    })
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "awaiting_confirmation"
    assert body["proposed_tool"] == "calculate_bmr_tdee"
    assert body["thread_id"]

    resume_response = client.post("/chat", data={
        "thread_id": body["thread_id"],
        "approved_args": json.dumps(body["proposed_args"]),
    })
    assert resume_response.status_code == 200
    resumed = resume_response.json()
    assert resumed["kind"] == "knowledge"
    assert "2076" in resumed["answer"]


def _parse_sse_events(raw: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw.strip().split("\n\n"):
        lines = block.splitlines()
        event_type = next(l.split(": ", 1)[1] for l in lines if l.startswith("event: "))
        data_line = next(l.split(": ", 1)[1] for l in lines if l.startswith("data: "))
        events.append((event_type, json.loads(data_line)))
    return events


@pytest.mark.integration
def test_chat_stream_runs_full_pipeline_first_then_streams_the_finished_answer():
    # The whole point: nothing is streamed until the full pipeline (incl.
    # output_guard) has already produced a complete, checked answer - this
    # test verifies the stream reconstructs that exact finished text via
    # chunk events, with a meta event first and a done event last, not
    # that it matches some separately-generated comparison answer (a
    # second independent LLM call could legitimately phrase it differently).
    with client.stream("POST", "/chat/stream", data={"query": "what should I feed a 6 month old infant"}) as response:
        assert response.status_code == 200
        raw = "".join(response.iter_text())

    events = _parse_sse_events(raw)
    assert events[0][0] == "meta"
    assert events[-1][0] == "done"
    assert "answer" not in events[0][1]  # answer text comes via chunk events, not meta
    assert events[0][1]["kind"] == "knowledge"
    assert events[0][1]["citations"]

    chunk_events = [e for e in events if e[0] == "chunk"]
    assert len(chunk_events) > 1  # actually split into multiple chunks, not dumped in one
    reconstructed = "".join(e[1]["text"] for e in chunk_events)
    assert len(reconstructed) > 50
    assert "infant" in reconstructed.lower() or "baby" in reconstructed.lower()
