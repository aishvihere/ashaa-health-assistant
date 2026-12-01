"""Web gateway: serves the website and lets its chat talk to the ASHAA API without the browser ever holding the key.

Why this exists
---------------
The backend (src/api/main.py) requires an X-API-Key on /chat, and that key must stay secret - anything shipped to a
browser can be copied. So the page's JavaScript calls THIS small server instead, same-origin, and this server forwards
the request to the backend with the key added. The key lives only in this process's environment.

What it does (and deliberately does not do)
-------------------------------------------
  GET    /api/health                   is the backend reachable? (the page shows Live / Offline)
  POST   /api/chat                     forwards the multipart form (query, file, thread_id, approved_args) unchanged
  DELETE /api/conversations/{id}       "forget this chat", for the visitor that owns it
  /                                    the static website (website/)

  * It does NOT parse or alter the request: the backend still validates the query length, file type, signature, page
    count, thread id and approved_args, and still applies its own per-visitor limits and the dollar budget.
  * Each browser gets a random, HttpOnly cookie that becomes X-Client-Id, so the backend rate-limits visitors
    separately. A visitor could clear cookies to get a fresh id, so the gateway ALSO enforces a per-IP limit (the
    backend's dollar budget and optional daily cap remain the hard stop).
  * Only the three API routes above are exposed; nothing else is proxied (no /usage, no arbitrary paths).
  * Backend 5xx bodies are replaced by a generic message so internals never reach the browser.

Run (from the repo root; the backend and Qdrant must already be running):
    uvicorn src.api.web:app --port 8080        ->  open http://127.0.0.1:8080

Environment (same .env as the backend):
    ASHAA_API_URL          backend base URL (default http://127.0.0.1:8000)
    ASHAA_API_KEY          shared secret the backend expects (required when the backend runs with ASHAA_ENV=prod)
    ASHAA_MAX_UPLOAD_BYTES upload cap, mirrors the backend (default 5000000)
    ASHAA_WEB_PER_MINUTE   per-IP requests per minute through the gateway (default 20)
    ASHAA_TRUST_PROXY      1 only behind your own reverse proxy that sets X-Forwarded-For
"""
from __future__ import annotations

import collections
import contextlib
import os
import re
import secrets
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

SITE_DIR = Path(__file__).resolve().parents[2] / "website"
COOKIE_NAME = "ashaa_cid"
_COOKIE_OK = re.compile(r"^web-[A-Za-z0-9_-]{16,64}$")          # must satisfy the backend's X-Client-Id pattern
_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")                # same as the backend's thread_id pattern
BACKEND_TIMEOUT_SECONDS = 120.0                                  # a lab report can take a while
HEALTH_TIMEOUT_SECONDS = 3.0
GENERIC_5XX = "ASHAA ran into a problem answering that. Please try again in a moment."


class _IpLimiter:
    """Tiny in-memory sliding window per IP. Right for a single process; use the proxy or Redis for several."""

    def __init__(self, limit: int, window_seconds: int = 60) -> None:
        self.limit, self.window = limit, window_seconds
        self.hits: dict[str, collections.deque[float]] = {}

    def hit(self, key: str) -> float:
        """Record a request; return 0 if allowed, else seconds to wait."""
        now = time.monotonic()
        q = self.hits.setdefault(key, collections.deque())
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return max(1.0, self.window - (now - q[0]))
        q.append(now)
        if len(self.hits) > 5000:                                # bound memory
            for k in [k for k, v in self.hits.items() if not v or now - v[-1] > self.window][:1000]:
                self.hits.pop(k, None)
        return 0.0


def _int_env(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name, "")).strip() or default)
    except ValueError:
        return default


def create_app(
    *,
    backend_url: str | None = None,
    api_key: str | None = None,
    site_dir: Path | None = SITE_DIR,
    transport: httpx.AsyncBaseTransport | None = None,
    per_minute: int | None = None,
    max_body: int | None = None,
    trust_proxy: bool | None = None,
) -> FastAPI:
    backend = (backend_url or os.environ.get("ASHAA_API_URL") or "http://127.0.0.1:8000").rstrip("/")
    key = (api_key if api_key is not None else os.environ.get("ASHAA_API_KEY", "")).strip() or None
    cap = max_body if max_body is not None else _int_env("ASHAA_MAX_UPLOAD_BYTES", 5_000_000) + 64 * 1024
    limiter = _IpLimiter(per_minute if per_minute is not None else _int_env("ASHAA_WEB_PER_MINUTE", 20))
    proxied = trust_proxy if trust_proxy is not None else os.environ.get("ASHAA_TRUST_PROXY", "").strip().lower() in ("1", "true", "yes")

    client = httpx.AsyncClient(base_url=backend, timeout=BACKEND_TIMEOUT_SECONDS, transport=transport)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await client.aclose()

    app = FastAPI(title="ASHAA web gateway", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------------ helpers
    def ip_of(request: Request) -> str:
        if proxied:
            fwd = request.headers.get("x-forwarded-for")
            if fwd:
                return fwd.split(",")[0].strip()[:64]
        return request.client.host if request.client else "unknown"

    def visitor_id(request: Request) -> tuple[str, bool]:
        cid = request.cookies.get(COOKIE_NAME, "")
        if _COOKIE_OK.match(cid):
            return cid, False
        return "web-" + secrets.token_urlsafe(18), True

    def finish(response: Response, request: Request, cid: str, is_new: bool) -> Response:
        if is_new:
            response.set_cookie(COOKIE_NAME, cid, max_age=30 * 86400, httponly=True, samesite="lax",
                                secure=request.url.scheme == "https")
        return response

    def backend_headers(cid: str, content_type: str | None = None) -> dict[str, str]:
        h = {"X-Client-Id": cid}
        if key:
            h["X-API-Key"] = key
        if content_type:
            h["Content-Type"] = content_type
        return h

    def relay(upstream: httpx.Response) -> Response:
        """Pass the backend's answer through, except that 5xx bodies (other than its deliberate 503) are replaced."""
        status = upstream.status_code
        if status >= 500 and status != 503:
            return JSONResponse({"detail": GENERIC_5XX}, status_code=502)
        out = Response(content=upstream.content, status_code=status, media_type="application/json")
        if "retry-after" in upstream.headers:
            out.headers["Retry-After"] = upstream.headers["retry-after"]
        return out

    def unreachable(exc: Exception) -> JSONResponse:
        if isinstance(exc, httpx.TimeoutException):
            return JSONResponse({"detail": "ASHAA took too long to answer. Please try again."}, status_code=504)
        return JSONResponse({"detail": "ASHAA's backend is not reachable right now."}, status_code=502)

    # ------------------------------------------------------------------ routes
    @app.get("/api/health")
    async def health() -> Response:
        try:
            r = await client.get("/health", timeout=HEALTH_TIMEOUT_SECONDS)
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        return JSONResponse({"status": "ok" if ok else "offline"}, status_code=200 if ok else 503)

    @app.post("/api/chat")
    async def chat(request: Request) -> Response:
        ctype = request.headers.get("content-type", "")
        if not ctype.lower().startswith("multipart/form-data"):
            return JSONResponse({"detail": "Unsupported request."}, status_code=415)
        try:
            declared = int(request.headers.get("content-length", ""))
        except ValueError:
            return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
        if declared > cap:
            return JSONResponse({"detail": "File too large (maximum 5 MB)."}, status_code=413)

        wait = limiter.hit(ip_of(request))
        if wait:
            return JSONResponse({"detail": "Too many requests - please wait a moment and try again."}, status_code=429,
                                headers={"Retry-After": str(int(wait) + 1)})

        body = bytearray()
        async for chunk in request.stream():                     # never trust Content-Length alone
            body.extend(chunk)
            if len(body) > cap:
                return JSONResponse({"detail": "File too large (maximum 5 MB)."}, status_code=413)

        cid, is_new = visitor_id(request)
        try:
            upstream = await client.post("/chat", content=bytes(body), headers=backend_headers(cid, ctype))
        except httpx.HTTPError as exc:
            return finish(unreachable(exc), request, cid, is_new)
        return finish(relay(upstream), request, cid, is_new)

    @app.delete("/api/conversations/{thread_id}")
    async def forget(request: Request, thread_id: str) -> Response:
        if not _THREAD_ID.match(thread_id):
            return JSONResponse({"detail": "Invalid thread_id."}, status_code=400)
        wait = limiter.hit(ip_of(request))
        if wait:
            return JSONResponse({"detail": "Too many requests - please wait a moment and try again."}, status_code=429,
                                headers={"Retry-After": str(int(wait) + 1)})
        cid, is_new = visitor_id(request)
        try:
            upstream = await client.delete(f"/conversations/{thread_id}", headers=backend_headers(cid))
        except httpx.HTTPError as exc:
            return finish(unreachable(exc), request, cid, is_new)
        return finish(relay(upstream), request, cid, is_new)

    # The website itself - mounted last so the API routes above win.
    if site_dir is not None and Path(site_dir).is_dir():
        app.mount("/", StaticFiles(directory=str(site_dir), html=True), name="site")

    return app


app = create_app()
