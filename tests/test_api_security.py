"""Tests for API auth, rate limits, the daily budget and input limits (src/api/security.py).

Everything runs against a fake model layer (src.api.main.handle_request is replaced), so no test can reach OpenAI,
and several tests assert that a rejected request never reaches the model at all.
"""
import io
import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import src.api.main as main
from src.api import security
from src.api.main import app
from src.api.security import DailyBudget, LimitState, SecurityConfig, SlidingWindow, load_security_config

KEY = "k" * 32


@pytest.fixture
def api(monkeypatch):
    calls = []

    def fake_handle_request(query=None, file=None, thread_id=None, confirm=None, owner=None):
        calls.append({"query": query, "file": file, "thread_id": thread_id, "confirm": confirm, "owner": owner})
        return {"kind": "knowledge", "result": {"answer": "ok", "retrieved": [], "cited_sources": []}}

    monkeypatch.setattr(main, "handle_request", fake_handle_request)
    saved = (app.state.security, app.state.limits)

    def configure(**kw):
        cfg = SecurityConfig(**{"per_minute": 1000, "per_day": 100000, "daily_cap": 10**7, "budget_usd": 0, **kw})   # dollar budget off here: see test_budget.py
        app.state.security, app.state.limits = cfg, LimitState.from_config(cfg)
        return cfg

    configure()
    yield SimpleNamespace(client=TestClient(app), configure=configure, calls=calls)
    app.state.security, app.state.limits = saved


def png(size=(40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, "PNG")
    return buf.getvalue()


def pdf(pages=1) -> bytes:
    imgs = [Image.new("RGB", (60, 60), "white") for _ in range(pages)]
    buf = io.BytesIO()
    imgs[0].save(buf, "PDF", save_all=True, append_images=imgs[1:])
    return buf.getvalue()


def post(api, headers=None, **data):
    return api.client.post("/chat", data=data, headers=headers or {})


# ------------------------------------------------------------------------------------------------ auth
def test_health_is_open_even_when_a_key_is_configured(api):
    api.configure(api_key=KEY)
    assert api.client.get("/health").status_code == 200


def test_missing_or_wrong_key_is_rejected_and_never_reaches_the_model(api):
    api.configure(api_key=KEY)
    r = post(api, query="hello there")
    assert r.status_code == 401 and r.headers["www-authenticate"] == "ApiKey"
    assert post(api, headers={"X-API-Key": "wrong"}, query="hello there").status_code == 401
    assert api.calls == []


def test_correct_key_is_accepted(api):
    api.configure(api_key=KEY)
    r = post(api, headers={"X-API-Key": KEY}, query="hello there")
    assert r.status_code == 200 and r.json()["answer"] == "ok" and len(api.calls) == 1


def test_stream_endpoint_is_protected_too(api):
    api.configure(api_key=KEY)
    assert api.client.post("/chat/stream", data={"query": "hello there"}).status_code == 401
    ok = api.client.post("/chat/stream", data={"query": "hello there"}, headers={"X-API-Key": KEY})
    assert ok.status_code == 200 and "event: done" in ok.text


def test_dev_mode_without_a_key_is_open(api):
    api.configure(api_key=None)
    assert post(api, query="hello there").status_code == 200


def test_repeated_wrong_keys_are_throttled(api):
    api.configure(api_key=KEY, failed_auth_per_minute=3)
    codes = [post(api, headers={"X-API-Key": f"bad{i}"}, query="hello there").status_code for i in range(5)]
    assert codes == [401, 401, 401, 429, 429]


def test_prod_refuses_to_start_without_a_strong_key():
    with pytest.raises(RuntimeError, match="requires ASHAA_API_KEY"):
        load_security_config({"ASHAA_ENV": "prod"})
    with pytest.raises(RuntimeError, match="too short"):
        load_security_config({"ASHAA_ENV": "prod", "ASHAA_API_KEY": "short"})
    with pytest.raises(RuntimeError, match="dev' or 'prod"):
        load_security_config({"ASHAA_ENV": "staging"})
    cfg = load_security_config({"ASHAA_ENV": "prod", "ASHAA_API_KEY": KEY})
    assert cfg.auth_enabled and cfg.per_minute == 6 and cfg.per_day == 60 and cfg.daily_cap == 0 and cfg.budget_usd == 5.0


def test_config_overrides_and_bad_numbers():
    cfg = load_security_config({"ASHAA_RATE_PER_MINUTE": "3", "ASHAA_DAILY_CAP": "nonsense",
                                "ASHAA_ALLOWED_ORIGINS": "https://a.example.com/, https://b.example.com", "ASHAA_TRUST_PROXY": "1"})
    assert cfg.env == "dev" and cfg.per_minute == 3 and cfg.daily_cap == 0           # bad number falls back to the default
    assert cfg.allowed_origins == ("https://a.example.com", "https://b.example.com") and cfg.trust_proxy


# ------------------------------------------------------------------------------------------------ rate limits
def test_per_minute_limit_returns_429_with_retry_after_and_stops_before_the_model(api):
    api.configure(per_minute=3)
    codes = [post(api, query="hello there").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    assert len(api.calls) == 3                                   # the rejected request never cost a model call
    r = post(api, query="hello there")
    assert int(r.headers["retry-after"]) >= 1


def test_per_day_limit(api):
    api.configure(per_day=2)
    codes = [post(api, query="hello there").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert "today" in post(api, query="hello there").json()["detail"]


def test_authenticated_visitors_are_limited_separately_by_client_id(api):
    api.configure(api_key=KEY, per_minute=2)
    a = {"X-API-Key": KEY, "X-Client-Id": "visitor-aaaa1111"}
    b = {"X-API-Key": KEY, "X-Client-Id": "visitor-bbbb2222"}
    assert [post(api, headers=a, query="hello there").status_code for _ in range(3)] == [200, 200, 429]
    assert post(api, headers=b, query="hello there").status_code == 200


def test_anonymous_callers_cannot_dodge_limits_by_inventing_client_ids(api):
    api.configure(api_key=None, per_minute=2)                      # no key configured: ids must be ignored
    codes = [post(api, headers={"X-Client-Id": f"made-up-id-{i:04d}"}, query="hello there").status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_global_daily_budget_returns_503(api):
    api.configure(daily_cap=2)
    assert [post(api, query="hello there").status_code for _ in range(3)] == [200, 200, 503]
    assert len(api.calls) == 2


def test_file_uploads_weigh_more_against_the_budget(api):
    api.configure(daily_cap=2)                                      # a file costs FILE_WEIGHT (3) > cap
    r = api.client.post("/chat", data={}, files={"file": ("r.png", png(), "image/png")})
    assert r.status_code == 503 and api.calls == []


def test_sliding_window_frees_capacity_after_the_window():
    t = [0.0]
    w = SlidingWindow(limit=3, window_seconds=60, clock=lambda: t[0])
    assert w.hit("a") == 0 and w.hit("a", weight=2) == 0
    wait = w.hit("a")
    assert 0 < wait <= 60
    t[0] = 61
    assert w.hit("a") == 0 and w.hit("b", weight=3) == 0           # keys are independent; weights count


def test_daily_budget_resets_at_utc_midnight():
    t = [1000.0]
    b = DailyBudget(cap=2, clock=lambda: t[0])
    assert b.spend() and b.spend() and not b.spend()
    t[0] += 86400
    assert b.spend()


# ------------------------------------------------------------------------------------------------ input validation
def test_overlong_message_is_rejected_before_the_model(api):
    api.configure(max_query_chars=50)
    assert post(api, query="x" * 51).status_code == 413 and api.calls == []
    assert post(api, query="x" * 50).status_code == 200


@pytest.mark.parametrize("bad", ["short", "has spaces in it!!", "../../etc/passwd", "a" * 65])   # "" means "no thread": FastAPI passes None
def test_malformed_thread_ids_are_rejected(api, bad):
    assert post(api, query="hello there", thread_id=bad).status_code == 400 and api.calls == []


def test_uuid_thread_id_is_accepted(api):
    assert post(api, query="hello there", thread_id="3f2b8c1e-5a4d-4e8e-9d0a-1b2c3d4e5f60").status_code == 200


def test_approved_args_must_be_a_small_json_object_and_is_passed_through(api):
    api.configure(max_approved_args_bytes=100)
    assert post(api, thread_id="abcdef123456", approved_args="[1, 2]").status_code == 400
    assert post(api, thread_id="abcdef123456", approved_args="not json").status_code == 400
    assert post(api, thread_id="abcdef123456", approved_args='{"x": "' + "y" * 200 + '"}').status_code == 413
    ok = post(api, thread_id="abcdef123456", approved_args='{"activity_level": "very_active"}')
    assert ok.status_code == 200 and api.calls[-1]["confirm"] == {"approved_args": {"activity_level": "very_active"}}


def test_empty_request_is_a_400_and_uses_no_quota(api):
    api.configure(per_minute=1)
    assert post(api).status_code == 400 and post(api).status_code == 400
    assert post(api, query="hello there").status_code == 200       # the invalid requests did not consume the single slot


# ------------------------------------------------------------------------------------------------ uploads
def upload(api, name, data, ctype="application/octet-stream"):
    return api.client.post("/chat", data={"query": "please read this"}, files={"file": (name, data, ctype)})


def test_valid_png_and_pdf_are_accepted_and_forwarded(api):
    assert upload(api, "report.png", png(), "image/png").status_code == 200
    assert upload(api, "report.pdf", pdf(), "application/pdf").status_code == 200
    assert [c["file"][1] for c in api.calls] == ["report.png", "report.pdf"] and api.calls[0]["file"][0].startswith(b"\x89PNG")


def test_unsupported_extension_is_415(api):
    assert upload(api, "run.exe", b"MZ" + b"\x00" * 50).status_code == 415 and api.calls == []


def test_content_that_does_not_match_the_extension_is_415(api):
    assert upload(api, "report.png", b"MZ\x90\x00" + b"\x00" * 200).status_code == 415
    assert upload(api, "report.pdf", png()).status_code == 415
    assert api.calls == []


def test_oversized_upload_is_rejected_by_content_length_before_parsing_and_by_the_chunked_reader(api):
    api.configure(max_upload_bytes=1000)
    assert upload(api, "big.png", png() + b"\x00" * 200_000).status_code == 413          # caught in the middleware
    import os
    buf = io.BytesIO()
    Image.frombytes("RGB", (100, 100), os.urandom(30_000)).save(buf, "PNG")              # incompressible: ~30 KB
    r = upload(api, "mid.png", buf.getvalue())                                           # under the header cap, over the file cap
    assert r.status_code == 413 and api.calls == []


def test_image_pixel_bomb_is_rejected(api):
    api.configure(max_image_pixels=1_000_000)
    buf = io.BytesIO()
    Image.new("L", (3000, 3000)).save(buf, "PNG")                                         # tiny file, huge canvas
    assert len(buf.getvalue()) < 100_000
    assert upload(api, "bomb.png", buf.getvalue()).status_code == 413 and api.calls == []


def test_pdf_page_cap(api):
    api.configure(max_pdf_pages=2)
    assert upload(api, "ok.pdf", pdf(2)).status_code == 200
    assert upload(api, "long.pdf", pdf(3)).status_code == 413


def test_corrupt_image_is_415(api):
    assert upload(api, "broken.png", b"\x89PNG\r\n\x1a\n" + b"not really a png").status_code == 415


# ------------------------------------------------------------------------------------------------ headers, logging, CORS
def test_security_headers_are_set(api):
    h = api.client.get("/health").headers
    assert h["x-content-type-options"] == "nosniff" and h["cache-control"] == "no-store" and h["x-frame-options"] == "DENY"


def test_access_log_never_contains_the_message_text(api, caplog):
    caplog.set_level(logging.INFO, logger="ashaa.api")
    post(api, query="SECRET-SYMPTOM-TEXT my chest hurts")
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "/chat" in text and "200" in text
    assert "SECRET-SYMPTOM-TEXT" not in text and "chest" not in text


def _small_app(origins):
    small = FastAPI()

    @small.get("/x")
    def x():
        return {"ok": True}

    security.install(small, SecurityConfig(allowed_origins=origins))
    return TestClient(small)


def test_cors_is_off_by_default():
    r = _small_app(()).get("/x", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in r.headers


def test_cors_allows_only_configured_origins():
    c = _small_app(("https://ui.example.com",))
    ok = c.options("/x", headers={"Origin": "https://ui.example.com", "Access-Control-Request-Method": "GET"})
    assert ok.headers["access-control-allow-origin"] == "https://ui.example.com"
    bad = c.options("/x", headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers
