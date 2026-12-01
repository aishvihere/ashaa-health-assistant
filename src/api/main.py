"""FastAPI layer exposing router.handle_request() over HTTP - the one
missing piece between a tested pipeline and something a real client (web
UI, future voice interface) can actually call.

Two endpoints share one dispatch helper (_handle_chat_request), which
mirrors handle_request(query, file, thread_id, confirm)'s own signature -
no new dispatch logic here, just an HTTP wrapper:

  /chat         returns the complete ChatResponse as one JSON object.
  /chat/stream  runs the exact same pipeline to completion FIRST, then
                streams the already-finished answer progressively (a
                typing-effect UX), as Server-Sent Events.

/chat/stream deliberately does NOT stream the model's raw token-by-token
generation. This system's safety design depends on checking the COMPLETE
answer before any of it reaches the user - output_guard can replace the
text entirely (forcing FALLBACK_PHRASE), and knowledge_agent_hitl appends
its "Computed values (verified)" block only after generation finishes.
Streaming raw generation would show text before those checks ever run,
which defeats the point of both. So the full pipeline always runs to
completion first; only the DELIVERY of the finished, already-checked
answer is progressive.

kind="awaiting_confirmation": a calculator tool call was proposed and
paused for review (see src.agents.router's docstring for why). The client
shows proposed_tool/proposed_args to the user, then calls /chat or
/chat/stream again with the same thread_id and approved_args (JSON-
encoded) - identical values means "approved as proposed," different/
filled-in ones mean "corrected."
"""
from __future__ import annotations

import asyncio
import json
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel

from src.agents.conversation_store import get_store
from src.agents.router import graph_thread_id, handle_request, knowledge_graph
from src.api import budget, security
from src.retrieval.retriever import SearchResult

app = FastAPI(title="ASHAA")
security.install(app)   # API key, rate limits, daily budget, headers - see src/api/security.py

# Small artificial delay between streamed chunks - without it, a fast local
# pipeline would otherwise deliver every chunk in one burst (no network
# latency to naturally space them out), defeating the visual point of
# streaming. Client-side rendering speed is a separate, later concern.
STREAM_CHUNK_DELAY_SECONDS = 0.03
STREAM_CHUNK_WORD_COUNT = 3  # words per chunk - small enough to look like typing, not line-by-line dumps


class Citation(BaseModel):
    author: str | None
    title: str | None
    url: str
    date: str | None


class LabValueOut(BaseModel):
    test_name: str
    value: str
    unit: str | None
    reference_range: str | None
    flag: str
    uncertain: bool = False  # OCR confidence too low to trust this number - see lab_agent


class ChatResponse(BaseModel):
    kind: Literal["emergency", "knowledge", "lab_report", "awaiting_confirmation"]
    answer: str = ""
    citations: list[Citation] = []
    lab_values: list[LabValueOut] | None = None
    needs_more_info: bool = False
    thread_id: str | None = None
    proposed_tool: str | None = None
    proposed_args: dict | None = None


def _resolve_citations(retrieved: list[SearchResult], cited_indices: list[int]) -> list[Citation]:
    citations = []
    for idx in cited_indices:
        if 1 <= idx <= len(retrieved):
            r = retrieved[idx - 1]
            citations.append(Citation(author=r.author, title=r.title, url=r.url, date=r.date))
    return citations


async def _handle_chat_request(
    request: Request,
    query: str | None,
    file: UploadFile | None,
    thread_id: str | None,
    approved_args: str | None,
) -> ChatResponse:
    # Order matters: cheap validation first (an invalid request costs nothing and uses no quota), then the rate /
    # spend limits, and only then the expensive work (reading and inspecting the upload, then the models).
    # API-key auth and the Content-Length cap already ran in the security middleware, before the body was parsed.
    cfg = request.app.state.security
    approved = security.parse_approved_args(approved_args, cfg)
    confirm = {"approved_args": approved} if approved is not None else None
    security.check_query(query, cfg)
    security.check_thread_id(thread_id)

    if confirm is None and not query and not file:
        raise HTTPException(status_code=400, detail="Provide a query, a file, or both.")

    security.enforce_limits(request, weight=security.FILE_WEIGHT if file is not None else 1)

    file_arg = None
    if file is not None:
        file_bytes = await security.read_limited(file, cfg)
        security.check_upload(file.filename, file_bytes, cfg)
        file_arg = (file_bytes, file.filename or "upload")

    # Dollar budget: reserve the worst case first (refused = no model is called), run the request while recording the
    # tokens of every model call it makes, then record what it actually cost. See src/api/budget.py.
    spend = request.app.state.limits.spend
    is_file = file_arg is not None
    ticket = None
    if spend.enabled:
        ticket = spend.begin(budget.RESERVE_FILE_USD if is_file else budget.RESERVE_TEXT_USD)
        if ticket is None:
            wait = spend.seconds_until_reset()
            raise HTTPException(status_code=503, detail=spend.exhausted_message(),
                                headers={"Retry-After": str(wait)} if wait else None)

    succeeded = False
    try:
        with get_usage_metadata_callback() as usage:
            routed = handle_request(query=query, file=file_arg, thread_id=thread_id, confirm=confirm,
                                    owner=security.client_id(request, cfg))
        succeeded = True
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if ticket is not None:
            spend.finish(ticket, budget.charge_for(usage.usage_metadata, succeeded=succeeded, is_file=is_file))

    kind = routed["kind"]
    result = routed["result"]

    if kind == "awaiting_confirmation":
        return ChatResponse(
            kind=kind,
            thread_id=result["thread_id"],
            proposed_tool=result["tool_name"],
            proposed_args=result["proposed_args"],
        )

    if kind == "lab_report":
        return ChatResponse(
            kind=kind,
            answer=result.summary,
            citations=_resolve_citations(result.retrieved, result.cited_sources),
            lab_values=[LabValueOut(**v.model_dump()) for v in result.values],
        )

    # "knowledge" or "emergency" - both are AgentState dicts
    citations = _resolve_citations(result.get("retrieved", []), result.get("cited_sources", []))
    return ChatResponse(
        kind=kind,
        answer=result["answer"],
        citations=citations,
        needs_more_info=result.get("needs_more_info", False),
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.delete("/conversations/{thread_id}")
def forget_conversation(request: Request, thread_id: str) -> dict:
    """Erase this visitor's stored history for a conversation (privacy: 'forget this chat'). Only the visitor that
    owns the conversation can delete it - the owner is part of the storage key."""
    security.check_thread_id(thread_id)
    owner = security.client_id(request, request.app.state.security)
    deleted = get_store().delete(owner, thread_id)
    try:   # also drop the in-process copy (pending approvals, last state)
        knowledge_graph.checkpointer.delete_thread(graph_thread_id(thread_id, owner))
    except Exception:  # noqa: BLE001 - best effort
        pass
    return {"deleted": deleted}


@app.get("/usage")
def usage(request: Request) -> dict:
    """Model spend against the budget. Needs the API key (the middleware protects this path); open in dev without a key."""
    return request.app.state.limits.spend.status()


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    query: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    thread_id: str | None = Form(default=None),
    approved_args: str | None = Form(default=None),
) -> ChatResponse:
    return await _handle_chat_request(request, query, file, thread_id, approved_args)


@app.post("/chat/stream")
async def chat_stream(
    request: Request,
    query: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
    thread_id: str | None = Form(default=None),
    approved_args: str | None = Form(default=None),
) -> StreamingResponse:
    response = await _handle_chat_request(request, query, file, thread_id, approved_args)

    async def event_stream():
        meta = response.model_dump(exclude={"answer"})
        yield f"event: meta\ndata: {json.dumps(meta)}\n\n"

        words = response.answer.split(" ")
        for i in range(0, len(words), STREAM_CHUNK_WORD_COUNT):
            chunk = " ".join(words[i:i + STREAM_CHUNK_WORD_COUNT])
            if i + STREAM_CHUNK_WORD_COUNT < len(words):
                chunk += " "
            yield f"event: chunk\ndata: {json.dumps({'text': chunk})}\n\n"
            await asyncio.sleep(STREAM_CHUNK_DELAY_SECONDS)

        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
