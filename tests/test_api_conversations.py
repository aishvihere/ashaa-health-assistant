"""API side of persistent memory: the visitor identity handed to the router, and the 'forget this conversation' endpoint."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import src.agents.conversation_store as cs
import src.api.main as main
from src.agents.conversation_store import ConversationStore, set_store
from src.api.main import app
from src.api.security import LimitState, SecurityConfig

KEY = "k" * 32
THREAD = "3f2b8c1e-5a4d-4e8e-9d0a-1b2c3d4e5f60"
HISTORY = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


@pytest.fixture
def api(monkeypatch, tmp_path):
    calls = []

    def fake_handle_request(query=None, file=None, thread_id=None, confirm=None, owner=None):
        calls.append({"thread_id": thread_id, "owner": owner})
        return {"kind": "knowledge", "result": {"answer": "ok", "retrieved": [], "cited_sources": []}}

    monkeypatch.setattr(main, "handle_request", fake_handle_request)
    saved_cfg, saved_store = (app.state.security, app.state.limits), cs._store
    store = ConversationStore(tmp_path / "c.sqlite")
    set_store(store)

    def configure(**kw):
        cfg = SecurityConfig(**{"per_minute": 1000, "per_day": 100000, "budget_usd": 0, **kw})
        app.state.security, app.state.limits = cfg, LimitState.from_config(cfg)

    configure()
    yield SimpleNamespace(client=TestClient(app), configure=configure, calls=calls, store=store)
    app.state.security, app.state.limits = saved_cfg
    cs._store = saved_store


def test_the_visitor_identity_is_handed_to_the_router(api):
    api.client.post("/chat", data={"query": "hello there", "thread_id": THREAD})
    assert api.calls[-1]["owner"] == "ip:testclient"                      # dev, no key: identified by IP
    api.configure(api_key=KEY)
    api.client.post("/chat", data={"query": "hello there", "thread_id": THREAD},
                    headers={"X-API-Key": KEY, "X-Client-Id": "visitor-aaaa1111"})
    assert api.calls[-1]["owner"] == "c:visitor-aaaa1111"                 # authenticated: the UI's per-visitor id
    api.client.post("/chat", data={"query": "hello there"}, headers={"X-API-Key": KEY})
    assert api.calls[-1]["owner"] == "ip:testclient"                      # authenticated but no visitor id -> IP


def test_forget_deletes_only_the_callers_conversation(api):
    api.store.save("ip:testclient", THREAD, HISTORY)
    api.store.save("c:someone-else-1", THREAD, HISTORY)                   # same thread id, different visitor
    r = api.client.delete(f"/conversations/{THREAD}")
    assert r.status_code == 200 and r.json() == {"deleted": True}
    assert api.store.load("ip:testclient", THREAD) == [] and api.store.load("c:someone-else-1", THREAD) == HISTORY
    assert api.client.delete(f"/conversations/{THREAD}").json() == {"deleted": False}   # already gone


def test_forget_rejects_malformed_thread_ids(api):
    assert api.client.delete("/conversations/short").status_code == 400
    assert api.client.delete("/conversations/" + "a" * 80).status_code == 400


def test_forget_needs_the_api_key_when_auth_is_on_and_targets_the_visitor_in_the_header(api):
    api.configure(api_key=KEY)
    api.store.save("c:visitor-aaaa1111", THREAD, HISTORY)
    api.store.save("c:visitor-bbbb2222", THREAD, HISTORY)
    assert api.client.delete(f"/conversations/{THREAD}").status_code == 401
    ok = api.client.delete(f"/conversations/{THREAD}", headers={"X-API-Key": KEY, "X-Client-Id": "visitor-aaaa1111"})
    assert ok.json() == {"deleted": True}
    assert api.store.load("c:visitor-aaaa1111", THREAD) == [] and api.store.load("c:visitor-bbbb2222", THREAD) == HISTORY


def test_an_anonymous_caller_cannot_delete_by_claiming_another_visitors_id(api):
    api.configure(api_key=None)                                           # no key configured: X-Client-Id is ignored
    api.store.save("c:visitor-aaaa1111", THREAD, HISTORY)
    r = api.client.delete(f"/conversations/{THREAD}", headers={"X-Client-Id": "visitor-aaaa1111"})
    assert r.json() == {"deleted": False} and api.store.load("c:visitor-aaaa1111", THREAD) == HISTORY
