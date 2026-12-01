"""Chainlit chat UI for ASHAA.

A thin HTTP client over the FastAPI /chat endpoint (src/api/main.py) - it
holds no agent logic of its own, just renders the API's ChatResponse
contract. This is the "web UI" client that main.py's docstring was written
for; a future voice interface would be a second client against the same
endpoint.

Run (two processes, from the repo root):
    uvicorn src.api.main:app --reload --port 8000
    chainlit run src/ui/app.py -w --port 8001
"""
from __future__ import annotations

import json
import os
import uuid

import chainlit as cl
import httpx
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("ASHAA_API_URL", "http://localhost:8000")
# Shared secret with the backend (src/api/security.py). Required there when ASHAA_API_KEY is set (always in prod).
API_KEY = os.getenv("ASHAA_API_KEY")


def _api_headers(thread_id: str) -> dict[str, str]:
    """Auth key plus a per-visitor id, so the backend's rate limits apply to each visitor separately instead of
    treating everyone behind this UI server as one client."""
    session_id = cl.user_session.get("id") or thread_id
    headers = {"X-Client-Id": f"ui-{session_id}"}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def _explain_http_error(exc: httpx.HTTPStatusError) -> str:
    """Plain-language message for the API's protective responses (limits, size, type, auth)."""
    status = exc.response.status_code
    try:
        detail = exc.response.json().get("detail", "")
    except ValueError:
        detail = ""
    if status == 429:
        wait = exc.response.headers.get("retry-after")
        return f"{detail or 'Too many requests.'}" + (f" (try again in about {wait} seconds)" if wait and wait.isdigit() else "")
    if status in (401, 403):
        return "ASHAA's backend refused this request - the chat UI is not configured with a valid API key. Please tell the site owner."
    if status in (400, 413, 415, 503) and detail:
        return str(detail)
    return f"The server returned an error ({status}). Please try again."


def _format_citations(citations: list[dict]) -> str:
    if not citations:
        return ""
    lines = ["\n\n**Sources:**"]
    for i, c in enumerate(citations, start=1):
        label_parts = [p for p in (c.get("title"), c.get("author"), c.get("date")) if p]
        label = " — ".join(label_parts) if label_parts else c.get("url", "")
        lines.append(f"{i}. [{label}]({c['url']})")
    return "\n".join(lines)


def _format_lab_values(values: list[dict]) -> str:
    if not values:
        return ""
    rows = ["\n\n| Test | Value | Reference range | Flag |", "|---|---|---|---|"]
    for v in values:
        value = f"{v['value']} {v['unit']}" if v.get("unit") else v["value"]
        flag = v.get("flag") or ""
        flag_display = f"**{flag}**" if flag and flag.upper() != "NORMAL" else flag
        if v.get("uncertain"):
            # never show a possibly-misread number as a confident high/low
            flag_display = "unclear - please verify"
        rows.append(f"| {v['test_name']} | {value} | {v.get('reference_range') or '-'} | {flag_display} |")
    return "\n".join(rows)


async def _show_listening() -> None:
    await cl.ElementSidebar.set_title("ASHAA")
    await cl.ElementSidebar.set_elements(
        [
            cl.Image(path="public/icon_listening.png", name="listening", display="inline", size="medium"),
            cl.Text(content="**Ashaa is listening...**", name="status", display="inline"),
        ]
    )


async def _hide_listening() -> None:
    await cl.ElementSidebar.set_elements([])


async def _call_chat_api(
    *,
    query: str | None,
    thread_id: str,
    file_bytes: bytes | None = None,
    file_name: str | None = None,
    approved_args: dict | None = None,
) -> dict:
    data: dict[str, str] = {"thread_id": thread_id}
    if query:
        data["query"] = query
    if approved_args is not None:
        data["approved_args"] = json.dumps(approved_args)

    files = None
    if file_bytes is not None:
        files = {"file": (file_name or "upload", file_bytes)}

    await _show_listening()
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{API_BASE_URL}/chat", data=data, files=files, headers=_api_headers(thread_id))
        resp.raise_for_status()
        return resp.json()
    finally:
        await _hide_listening()


async def _handle_response(payload: dict) -> None:
    kind = payload["kind"]

    if kind == "awaiting_confirmation":
        await _handle_confirmation(payload)
        return

    if kind == "emergency":
        await cl.Message(content=f"🚨 **This may be an emergency.**\n\n{payload['answer']}").send()
        return

    content = payload.get("answer", "")
    if kind == "lab_report":
        content += _format_lab_values(payload.get("lab_values") or [])
    content += _format_citations(payload.get("citations") or [])

    if payload.get("needs_more_info"):
        content += "\n\n_I need a bit more information to answer this well - could you clarify?_"

    await cl.Message(content=content).send()


async def _handle_confirmation(payload: dict) -> None:
    tool_name = payload["proposed_tool"]
    proposed_args = payload["proposed_args"]
    thread_id = payload["thread_id"]
    cl.user_session.set("thread_id", thread_id)

    args_block = "\n".join(f"- **{k}**: {v}" for k, v in proposed_args.items())
    res = await cl.AskActionMessage(
        content=f"Before I run this, please confirm:\n\n**{tool_name}**\n{args_block}",
        actions=[
            cl.Action(name="approve", payload={"value": "approve"}, label="✅ Approve"),
            cl.Action(name="edit", payload={"value": "edit"}, label="✏️ Edit values"),
            cl.Action(name="cancel", payload={"value": "cancel"}, label="❌ Cancel"),
        ],
    ).send()

    choice = (res or {}).get("payload", {}).get("value")

    if choice is None or choice == "cancel":
        await cl.Message(content="Okay, I've cancelled that calculation.").send()
        return

    if choice == "edit":
        ask = await cl.AskUserMessage(
            content=(
                "Send the corrected values as JSON, for example:\n"
                f"`{json.dumps(proposed_args)}`"
            ),
            timeout=180,
        ).send()
        if ask is None:
            await cl.Message(content="No changes received - cancelled.").send()
            return
        try:
            approved_args = json.loads(ask["output"])
        except json.JSONDecodeError:
            await cl.Message(content="That wasn't valid JSON - cancelled. Ask your question again.").send()
            return
    else:
        approved_args = proposed_args

    try:
        result = await _call_chat_api(query=None, thread_id=thread_id, approved_args=approved_args)
    except httpx.HTTPStatusError as exc:
        await cl.Message(content=_explain_http_error(exc)).send()
        return
    except httpx.HTTPError as exc:
        await cl.Message(content=f"Something went wrong confirming that: {exc}").send()
        return

    await _handle_response(result)


@cl.set_starters
async def starters() -> list[cl.Starter]:
    return [
        cl.Starter(
            label="Explain a condition",
            message="Can you explain what diabetes is and how it's usually managed?",
            icon="/public/icons/heart-pulse.svg",
        ),
        cl.Starter(
            label="Understand my lab report",
            message="I'm going to attach a lab report - can you help me understand what it means?",
            icon="/public/icons/lab-report.svg",
        ),
        cl.Starter(
            label="Calculate my BMR",
            message="Can you calculate my BMR? I'm a 30 year old male, 75kg, 178cm, moderately active.",
            icon="/public/icons/calculator.svg",
        ),
        cl.Starter(
            label="Get nutrition advice",
            message="What foods help manage high blood pressure?",
            icon="/public/icons/leaf.svg",
        ),
    ]


@cl.on_chat_start
async def start() -> None:
    cl.user_session.set("thread_id", str(uuid.uuid4()))


@cl.on_message
async def on_message(message: cl.Message) -> None:
    thread_id = cl.user_session.get("thread_id")

    file_bytes = None
    file_name = None
    for element in message.elements:
        mime = getattr(element, "mime", "") or ""
        if mime.startswith("application/pdf") or mime.startswith("image/"):
            path = getattr(element, "path", None)
            if path:
                with open(path, "rb") as f:
                    file_bytes = f.read()
                file_name = getattr(element, "name", None) or "upload"
            break

    if not message.content and file_bytes is None:
        await cl.Message(content="Please type a question or attach a file.").send()
        return

    try:
        result = await _call_chat_api(
            query=message.content or None,
            thread_id=thread_id,
            file_bytes=file_bytes,
            file_name=file_name,
        )
    except httpx.HTTPStatusError as exc:
        await cl.Message(content=_explain_http_error(exc)).send()
        return
    except httpx.HTTPError as exc:
        await cl.Message(content=f"Couldn't reach ASHAA's backend: {exc}").send()
        return

    await _handle_response(result)
