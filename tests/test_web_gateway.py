"""The web gateway forwards the chat to the backend with the secret key added server-side (no network, no model)."""
import httpx
from fastapi.testclient import TestClient

from src.api.web import COOKIE_NAME, create_app

KEY = "k" * 40


def _form(**fields):
    """Multipart text fields, like the page's FormData (httpx makes it multipart when files= is given)."""
    return {k: (None, v) for k, v in fields.items()}


def _backend(calls, status=200, body=None, boom=None):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if boom:
            raise boom
        return httpx.Response(status, json=body if body is not None else {"kind": "knowledge", "answer": "hi"},
                              headers={"retry-after": "7"} if status == 429 else {})
    return httpx.MockTransport(handler)


def _client(calls, **kw):
    transport = kw.pop("transport", None) or _backend(calls)
    return TestClient(create_app(backend_url="http://backend", api_key=KEY, site_dir=None, transport=transport, **kw))


def test_chat_is_forwarded_with_key_and_a_visitor_id_but_the_browser_never_sees_the_key():
    calls = []
    c = _client(calls)
    r = c.post("/api/chat", files=_form(query="what is anaemia", thread_id="abcdefgh12"))
    assert r.status_code == 200 and r.json()["answer"] == "hi"
    sent = calls[0]
    assert sent.url.path == "/chat" and sent.headers["x-api-key"] == KEY
    assert sent.headers["x-client-id"].startswith("web-") and sent.headers["content-type"].startswith("multipart/form-data")
    assert b"what is anaemia" in sent.content
    assert KEY not in r.text and "x-api-key" not in {k.lower() for k in r.headers}


def test_the_same_browser_keeps_the_same_visitor_id_and_a_new_one_gets_its_own():
    calls = []
    c = _client(calls)
    c.post("/api/chat", files=_form(query="a"))
    assert COOKIE_NAME in c.cookies
    c.post("/api/chat", files=_form(query="b"))
    assert calls[0].headers["x-client-id"] == calls[1].headers["x-client-id"]
    other = _client(calls)
    other.post("/api/chat", files=_form(query="c"))
    assert other.cookies[COOKIE_NAME] != c.cookies[COOKIE_NAME]


def test_a_forged_cookie_is_replaced_not_forwarded():
    calls = []
    c = _client(calls)
    c.cookies.set(COOKIE_NAME, "x" * 5)
    c.post("/api/chat", files=_form(query="a"))
    assert calls[0].headers["x-client-id"] != "x" * 5 and calls[0].headers["x-client-id"].startswith("web-")


def test_non_multipart_and_oversized_requests_never_reach_the_backend():
    calls = []
    c = _client(calls, max_body=2000)
    assert c.post("/api/chat", json={"query": "a"}).status_code == 415
    assert c.post("/api/chat", files=_form(query="a" * 5000)).status_code == 413
    assert calls == []


def test_per_ip_limit_returns_429_with_retry_after():
    calls = []
    c = _client(calls, per_minute=2)
    assert c.post("/api/chat", files=_form(query="a")).status_code == 200
    assert c.post("/api/chat", files=_form(query="a")).status_code == 200
    r = c.post("/api/chat", files=_form(query="a"))
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1 and len(calls) == 2


def test_backend_protective_responses_pass_through_with_retry_after():
    calls = []
    c = _client(calls, transport=_backend(calls, 429, {"detail": "Too many requests."}))
    r = c.post("/api/chat", files=_form(query="a"))
    assert r.status_code == 429 and r.json()["detail"] == "Too many requests." and r.headers["retry-after"] == "7"


def test_backend_errors_are_replaced_so_internals_do_not_leak():
    calls = []
    c = _client(calls, transport=_backend(calls, 500, {"detail": "Traceback secret internals"}))
    r = c.post("/api/chat", files=_form(query="a"))
    assert r.status_code == 502 and "secret" not in r.text


def test_backend_down_is_a_clear_502_not_a_crash():
    calls = []
    c = _client(calls, transport=_backend(calls, boom=httpx.ConnectError("down")))
    r = c.post("/api/chat", files=_form(query="a"))
    assert r.status_code == 502 and "not reachable" in r.json()["detail"]


def test_health_reports_live_or_offline():
    calls = []
    assert _client(calls).get("/api/health").json() == {"status": "ok"}
    down = _client(calls, transport=_backend(calls, boom=httpx.ConnectError("down")))
    r = down.get("/api/health")
    assert r.status_code == 503 and r.json() == {"status": "offline"}


def test_forget_validates_the_thread_id_and_forwards_the_delete():
    calls = []
    c = _client(calls)
    assert c.delete("/api/conversations/bad!").status_code == 400
    r = c.delete("/api/conversations/abcdefgh12")
    assert r.status_code == 200 and calls[-1].method == "DELETE" and calls[-1].url.path == "/conversations/abcdefgh12"
    assert calls[-1].headers["x-api-key"] == KEY


def test_only_the_three_api_routes_are_exposed():
    calls = []
    c = _client(calls)
    for path in ("/usage", "/api/usage", "/chat/stream", "/api/chat/stream"):
        assert c.get(path).status_code in (404, 405)
    assert calls == []
