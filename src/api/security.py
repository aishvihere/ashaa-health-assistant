"""API protection for the ASHAA backend: authentication, rate limits, a daily spend cap and input limits.

Threat model (a public portfolio demo that costs real money per question): strangers calling the API directly,
scripts hammering it to run up the OpenAI bill, oversized or disguised uploads, and attempts to guess the key.

What is enforced, and where
  middleware (runs BEFORE the request body is parsed - FastAPI would otherwise read an upload first):
      API key (header X-API-Key, constant-time compare) on POST /chat and /chat/stream
      throttling of failed key attempts per IP
      Content-Length cap (413) - a chunked body without a length is caught later by read_limited()
      security headers on every response; one access-log line per request (never the message text)
  handler (after cheap validation):
      per-client rate limits (per minute, per day), then an optional global request-count cap (weights: a file
      upload counts 3), then the DOLLAR budget (src/api/budget.py) which is the real spend cap
      query length, thread_id format, approved_args size/shape
      uploads: extension AND magic bytes must agree, size cap, image pixel cap (decompression bombs), PDF page cap

Modes (ASHAA_ENV): "dev" (default) - no key needed unless ASHAA_API_KEY is set, lenient limits;
"prod" - refuses to start without a strong ASHAA_API_KEY, strict limits.

Limits are in memory and per process. That is right for one server; with several workers or instances each has
its own counters, so move them to Redis (or enforce at the proxy) before scaling out. Put a body-size limit at the
reverse proxy as well (for example Caddy `request_body { max_size 6MB }`).
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.budget import SpendBudget

logger = logging.getLogger("ashaa.api")

PROTECTED_PATHS = frozenset({"/chat", "/chat/stream"})
FILE_WEIGHT = 3
_CLIENT_ID = re.compile(r"^[A-Za-z0-9_.:-]{8,128}$")
_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_ALLOWED_EXT = {".pdf": "pdf", ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg"}
_MAGIC = {"pdf": b"%PDF-", "png": b"\x89PNG\r\n\x1a\n", "jpeg": b"\xff\xd8\xff"}
SECURITY_HEADERS = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                    "X-Frame-Options": "DENY"}


# --------------------------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class SecurityConfig:
    env: str = "dev"
    api_key: str | None = None
    per_minute: int = 60
    per_day: int = 1000
    daily_cap: int = 0                  # optional request-count cap across all visitors; 0 = off (the dollar budget is the spend cap)
    max_query_chars: int = 2000
    max_upload_bytes: int = 5_000_000
    max_pdf_pages: int = 10
    max_image_pixels: int = 25_000_000
    max_approved_args_bytes: int = 2000
    failed_auth_per_minute: int = 20
    allowed_origins: tuple[str, ...] = ()
    trust_proxy: bool = False
    budget_usd: float = 5.0             # dollar cap on model spend (src/api/budget.py); 0 = off
    budget_period: str = "month"       # day | month | total
    ledger_path: str | None = None      # default: data/spend_ledger.json

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    @property
    def max_request_bytes(self) -> int:
        return self.max_upload_bytes + 64 * 1024   # multipart framing and the text fields


def _int(environ, name: str, default: int) -> int:
    try:
        return int(str(environ.get(name, "")).strip() or default)
    except ValueError:
        return default


def _float(environ, name: str, default: float) -> float:
    try:
        return float(str(environ.get(name, "")).strip() or default)
    except ValueError:
        return default


def load_security_config(environ=None) -> SecurityConfig:
    env_map = os.environ if environ is None else environ
    env = (env_map.get("ASHAA_ENV") or "dev").strip().lower()
    if env not in ("dev", "prod"):
        raise RuntimeError(f"ASHAA_ENV must be 'dev' or 'prod', got {env!r}")
    key = (env_map.get("ASHAA_API_KEY") or "").strip() or None
    if env == "prod":
        if not key:
            raise RuntimeError("ASHAA_ENV=prod requires ASHAA_API_KEY. Generate one with: "
                               "python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
        if len(key) < 24:
            raise RuntimeError("ASHAA_API_KEY is too short (use at least 24 characters, e.g. secrets.token_urlsafe(32))")
    strict = env == "prod"
    period = (env_map.get("ASHAA_BUDGET_PERIOD") or "month").strip().lower()
    if period not in ("day", "month", "total"):
        raise RuntimeError(f"ASHAA_BUDGET_PERIOD must be day, month or total, got {period!r}")
    origins = tuple(o.strip().rstrip("/") for o in (env_map.get("ASHAA_ALLOWED_ORIGINS") or "").split(",") if o.strip())
    return SecurityConfig(
        env=env, api_key=key,
        per_minute=_int(env_map, "ASHAA_RATE_PER_MINUTE", 6 if strict else 60),
        per_day=_int(env_map, "ASHAA_RATE_PER_DAY", 60 if strict else 1000),
        daily_cap=_int(env_map, "ASHAA_DAILY_CAP", 0),
        budget_usd=_float(env_map, "ASHAA_BUDGET_USD", 5.0), budget_period=period,
        ledger_path=(env_map.get("ASHAA_LEDGER_PATH") or "").strip() or None,
        max_query_chars=_int(env_map, "ASHAA_MAX_QUERY_CHARS", 2000),
        max_upload_bytes=_int(env_map, "ASHAA_MAX_UPLOAD_BYTES", 5_000_000),
        max_pdf_pages=_int(env_map, "ASHAA_MAX_PDF_PAGES", 10),
        allowed_origins=origins,
        trust_proxy=str(env_map.get("ASHAA_TRUST_PROXY", "")).strip().lower() in ("1", "true", "yes"),
    )


# --------------------------------------------------------------------------------------------- limiters
class SlidingWindow:
    """Weighted sliding-window counter per key. hit() returns 0.0 when allowed (and records it), otherwise the
    number of seconds until it would be allowed. `clock` is injectable for tests."""

    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_seconds, clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, weight: int = 1) -> float:
        now = self.clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0][0] <= now - self.window:
                q.popleft()
            used = sum(w for _, w in q)
            if used + weight > self.limit:
                need, freed = used + weight - self.limit, 0
                for ts, w in q:
                    freed += w
                    if freed >= need:
                        return max(ts + self.window - now, 0.001)
                return self.window
            q.append((now, weight))
            if len(self._hits) > 20000:   # forget idle keys so memory can't grow without bound
                for k in [k for k, d in self._hits.items() if not d or d[-1][0] <= now - self.window]:
                    del self._hits[k]
            return 0.0


class DailyBudget:
    """Global request budget that resets at 00:00 UTC. The last line of defence for the OpenAI bill."""

    def __init__(self, cap: int, clock=time.time):
        self.cap, self.clock, self._day, self._used = cap, clock, None, 0
        self._lock = threading.Lock()

    def spend(self, weight: int = 1) -> bool:
        if self.cap <= 0:   # disabled
            return True
        with self._lock:
            today = int(self.clock() // 86400)
            if today != self._day:
                self._day, self._used = today, 0
            if self._used + weight > self.cap:
                return False
            self._used += weight
            return True


@dataclass
class LimitState:
    minute: SlidingWindow
    day: SlidingWindow
    auth_fail: SlidingWindow
    budget: DailyBudget
    spend: "SpendBudget"

    @classmethod
    def from_config(cls, cfg: SecurityConfig) -> "LimitState":
        return cls(SlidingWindow(cfg.per_minute, 60), SlidingWindow(cfg.per_day, 86400),
                   SlidingWindow(cfg.failed_auth_per_minute, 60), DailyBudget(cfg.daily_cap),
                   SpendBudget(cfg.budget_usd, cfg.budget_period, cfg.ledger_path))


# --------------------------------------------------------------------------------------------- request helpers
def client_ip(request: Request, cfg: SecurityConfig) -> str:
    if cfg.trust_proxy:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


def client_id(request: Request, cfg: SecurityConfig) -> str:
    """Identity used for rate limits. The chat UI forwards a per-visitor id in X-Client-Id; it is honoured ONLY for
    requests that passed API-key auth, so an anonymous caller cannot dodge limits by inventing ids."""
    if getattr(request.state, "authenticated", False):
        cid = request.headers.get("x-client-id", "")
        if _CLIENT_ID.match(cid):
            return "c:" + cid
    return "ip:" + client_ip(request, cfg)


def _reject(status: int, detail: str, retry: float | None = None, headers: dict | None = None) -> JSONResponse:
    h = dict(headers or {})
    if retry is not None:
        h["Retry-After"] = str(max(1, math.ceil(retry)))
    return JSONResponse({"detail": detail}, status_code=status, headers=h)


def enforce_limits(request: Request, weight: int = 1) -> None:
    cfg: SecurityConfig = request.app.state.security
    limits: LimitState = request.app.state.limits
    cid = client_id(request, cfg)
    wait = limits.minute.hit(cid, weight)
    if wait:
        raise HTTPException(429, "Too many requests - please wait a moment and try again.",
                            headers={"Retry-After": str(max(1, math.ceil(wait)))})
    wait = limits.day.hit(cid, weight)
    if wait:
        raise HTTPException(429, "You've reached today's limit for this demo. Please come back tomorrow.",
                            headers={"Retry-After": str(max(1, math.ceil(wait)))})
    if not limits.budget.spend(weight):
        raise HTTPException(503, "ASHAA has reached its daily capacity. Please try again tomorrow.",
                            headers={"Retry-After": "3600"})


# --------------------------------------------------------------------------------------------- input validation
def check_query(query: str | None, cfg: SecurityConfig) -> None:
    if query is not None and len(query) > cfg.max_query_chars:
        raise HTTPException(413, f"Message too long (maximum {cfg.max_query_chars} characters).")


def check_thread_id(thread_id: str | None) -> None:
    if thread_id is not None and not _THREAD_ID.match(thread_id):
        raise HTTPException(400, "Invalid thread_id.")


def parse_approved_args(raw: str | None, cfg: SecurityConfig) -> dict | None:
    if raw is None:
        return None
    if len(raw.encode("utf-8")) > cfg.max_approved_args_bytes:
        raise HTTPException(413, "approved_args too large.")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "approved_args must be valid JSON") from exc
    if not isinstance(value, dict):
        raise HTTPException(400, "approved_args must be a JSON object")
    return value


async def read_limited(file: UploadFile, cfg: SecurityConfig) -> bytes:
    """Reads an upload in chunks and stops as soon as it exceeds the cap (so a chunked body with no Content-Length
    can't be pulled into memory in full)."""
    data = bytearray()
    while chunk := await file.read(64 * 1024):
        data += chunk
        if len(data) > cfg.max_upload_bytes:
            raise HTTPException(413, f"File too large (maximum {cfg.max_upload_bytes // 1_000_000} MB).")
    return bytes(data)


def check_upload(filename: str | None, data: bytes, cfg: SecurityConfig) -> None:
    kind = _ALLOWED_EXT.get(Path(filename or "").suffix.lower())
    if kind is None:
        raise HTTPException(415, "Unsupported file type. Please upload a PDF, PNG or JPEG.")
    if not data.startswith(_MAGIC[kind]):
        raise HTTPException(415, "The file's content does not match its type.")
    if kind == "pdf":
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(data)) as pdf:
                pages = len(pdf.pages)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(415, "That PDF could not be read.") from exc
        if pages > cfg.max_pdf_pages:
            raise HTTPException(413, f"PDF has too many pages (maximum {cfg.max_pdf_pages}).")
    else:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(data)) as im:   # reads the header only
                width, height = im.size
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(415, "That image could not be read.") from exc
        if width * height > cfg.max_image_pixels:
            raise HTTPException(413, "Image dimensions are too large.")


# --------------------------------------------------------------------------------------------- middleware / install
async def _security_middleware(request: Request, call_next):
    cfg: SecurityConfig = request.app.state.security
    limits: LimitState = request.app.state.limits
    started, rid = time.perf_counter(), uuid.uuid4().hex[:8]
    request.state.authenticated = False

    path = request.url.path
    if (path in PROTECTED_PATHS and request.method == "POST") or path == "/usage" or (
            request.method == "DELETE" and path.startswith("/conversations/")):
        if cfg.auth_enabled:
            given = request.headers.get("x-api-key", "")
            request.state.authenticated = hmac.compare_digest(given.encode("utf-8"), cfg.api_key.encode("utf-8"))
            if not request.state.authenticated:
                wait = limits.auth_fail.hit(client_ip(request, cfg))
                if wait:
                    return _reject(429, "Too many failed attempts.", retry=wait)
                return _reject(401, "Invalid or missing API key.", headers={"WWW-Authenticate": "ApiKey"})
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > cfg.max_request_bytes:
            return _reject(413, f"Request too large (maximum {cfg.max_upload_bytes // 1_000_000} MB).")

    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    # never log the message text, file names or health details - only who (hashed), what path, and the outcome
    who = hashlib.sha256(client_id(request, cfg).encode("utf-8")).hexdigest()[:8]
    logger.info("rid=%s %s %s -> %s %.0fms client=%s", rid, request.method, request.url.path, response.status_code,
                (time.perf_counter() - started) * 1000, who)
    return response


def install(app: FastAPI, cfg: SecurityConfig | None = None) -> SecurityConfig:
    """Attach auth, limits, headers and (optionally) CORS to `app`. Config comes from the environment by default."""
    cfg = cfg or load_security_config()
    app.state.security = cfg
    app.state.limits = LimitState.from_config(cfg)
    app.middleware("http")(_security_middleware)
    if cfg.allowed_origins:   # the Chainlit UI calls the API server-to-server, so CORS is normally NOT needed
        app.add_middleware(CORSMiddleware, allow_origins=list(cfg.allowed_origins), allow_credentials=False,
                           allow_methods=["GET", "POST"], allow_headers=["X-API-Key", "X-Client-Id", "Content-Type"])
    if not cfg.auth_enabled:
        logger.warning("ASHAA_API_KEY is not set: API authentication is DISABLED (%s mode)", cfg.env)
    return cfg
