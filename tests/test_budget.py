"""Tests for the dollar budget (src/api/budget.py) and its use in the API. Fake models only - nothing here can bill."""
import io
import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from PIL import Image
from typing_extensions import TypedDict

import src.api.main as main
from src.api import budget
from src.api.budget import SpendBudget, charge_for, cost_of, price_for
from src.api.main import app
from src.api.security import LimitState, SecurityConfig, load_security_config

MODEL = "gpt-4o-2024-08-06"


def ts(y, m, d, h=0):
    return datetime(y, m, d, h, tzinfo=timezone.utc).timestamp()


def fake_llm(input_tokens=4000, output_tokens=500, model=MODEL):
    msg = AIMessage(content="hello", usage_metadata={"input_tokens": input_tokens, "output_tokens": output_tokens,
                                                     "total_tokens": input_tokens + output_tokens},
                    response_metadata={"model_name": model})
    return GenericFakeChatModel(messages=iter([msg]))


# ------------------------------------------------------------------------------------------------ pricing
def test_price_lookup_uses_the_longest_matching_prefix():
    assert price_for("gpt-4o-2024-08-06") == (2.50, 10.00)
    assert price_for("gpt-4o-mini-2024-07-18") == (0.15, 0.60)
    assert price_for("some-unknown-model") == budget.DEFAULT_PRICE                # unknown -> pessimistic


def test_cost_of_adds_token_prices_and_the_embedding_overhead():
    c = cost_of({MODEL: {"input_tokens": 4000, "output_tokens": 500}})
    assert c == pytest.approx(4000 / 1e6 * 2.5 + 500 / 1e6 * 10 + budget.EMBEDDING_OVERHEAD_USD)
    assert cost_of({}) == budget.EMBEDDING_OVERHEAD_USD


def test_charge_floor_applies_only_when_a_successful_request_reported_no_usage():
    assert charge_for({MODEL: {"input_tokens": 1000, "output_tokens": 100}}, succeeded=True, is_file=False) < 0.01
    assert charge_for({}, succeeded=True, is_file=False) == budget.MIN_CHARGE_TEXT_USD
    assert charge_for({}, succeeded=True, is_file=True) == budget.MIN_CHARGE_FILE_USD
    assert charge_for({}, succeeded=False, is_file=False) == budget.EMBEDDING_OVERHEAD_USD


def test_usage_callback_sees_model_calls_made_inside_a_langgraph_node():
    """The cap depends on this: calls made inside agent nodes (not just direct calls) must be counted."""
    llm = fake_llm()

    class S(TypedDict):
        out: str

    def node(state: S) -> S:
        return {"out": llm.invoke("hi").content}

    g = StateGraph(S)
    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    with get_usage_metadata_callback() as cb:
        g.compile().invoke({"out": ""})
    assert cb.usage_metadata[MODEL]["input_tokens"] == 4000 and cb.usage_metadata[MODEL]["output_tokens"] == 500


# ------------------------------------------------------------------------------------------------ ledger
def test_spend_accumulates_and_the_cap_is_enforced(tmp_path):
    b = SpendBudget(1.00, path=tmp_path / "l.json")
    t = b.begin(0.06)
    b.finish(t, 0.95)
    assert b.status()["spent_usd"] == 0.95 and b.status()["remaining_usd"] == 0.05
    assert b.begin(0.06) is None                                   # 0.95 + 0.06 > 1.00
    assert b.begin(0.04) is not None


def test_in_flight_reservations_stop_concurrent_requests_overshooting(tmp_path):
    b = SpendBudget(0.10, path=tmp_path / "l.json")
    first = b.begin(0.06)
    assert first is not None and b.begin(0.06) is None             # 0.06 reserved, a second 0.06 would exceed 0.10
    b.finish(first, 0.02)                                          # reservation released, only the actual cost kept
    assert b.begin(0.06) is not None


def test_the_ledger_survives_a_restart(tmp_path):
    path = tmp_path / "l.json"
    b1 = SpendBudget(5, path=path)
    b1.finish(b1.begin(0.06), 1.5)
    b2 = SpendBudget(5, path=path)                                 # a fresh process reading the same file
    assert b2.status()["spent_usd"] == 1.5 and b2.status()["requests"] == 1
    assert json.loads(path.read_text())["period"] == b2.status()["period_key"]


def test_monthly_budget_resets_on_the_first_of_the_month(tmp_path):
    t = [ts(2026, 11, 30, 23)]
    b = SpendBudget(5, "month", tmp_path / "l.json", clock=lambda: t[0])
    b.finish(b.begin(0.06), 4.99)
    assert b.begin(0.06) is None
    t[0] = ts(2026, 12, 1, 0)
    assert b.begin(0.06) is not None and b.status()["spent_usd"] == 0


def test_daily_and_total_periods(tmp_path):
    t = [ts(2026, 11, 20, 12)]
    d = SpendBudget(1, "day", tmp_path / "d.json", clock=lambda: t[0])
    tot = SpendBudget(1, "total", tmp_path / "t.json", clock=lambda: t[0])
    d.finish(d.begin(0.06), 0.99)
    tot.finish(tot.begin(0.06), 0.99)
    t[0] = ts(2026, 11, 21, 1)
    assert d.begin(0.06) is not None                                # a new day
    assert tot.begin(0.06) is None and tot.seconds_until_reset() is None   # "total" never resets


def test_ledger_from_an_earlier_period_is_ignored_on_load(tmp_path):
    path = tmp_path / "l.json"
    path.write_text(json.dumps({"period": "2026-10", "spent_usd": 4.99, "requests": 99}))
    assert SpendBudget(5, "month", path, clock=lambda: ts(2026, 11, 5)).status()["spent_usd"] == 0


def test_a_corrupt_ledger_fails_closed_not_open(tmp_path, caplog):
    path = tmp_path / "l.json"
    path.write_text("{ this is not json")
    caplog.set_level(logging.ERROR, logger="ashaa.api")
    b = SpendBudget(5, path=path)
    assert b.begin(0.06) is None and "unreadable" in caplog.text    # budget treated as used up
    path.unlink()                                                  # deleting the file is the deliberate reset
    assert SpendBudget(5, path=path).begin(0.06) is not None


def test_zero_cap_disables_the_budget(tmp_path):
    assert not SpendBudget(0, path=tmp_path / "l.json").enabled


def test_seconds_until_reset_and_messages(tmp_path):
    b = SpendBudget(5, "month", tmp_path / "l.json", clock=lambda: ts(2026, 11, 30, 12))
    assert b.seconds_until_reset() == 12 * 3600
    assert "this month" in b.exhausted_message() and "next month" in b.exhausted_message()
    assert "free portfolio demo" in b.exhausted_message()
    with pytest.raises(ValueError):
        SpendBudget(5, "week")


def test_config_defaults_to_a_five_dollar_monthly_budget_and_validates_the_period():
    cfg = load_security_config({})
    assert cfg.budget_usd == 5.0 and cfg.budget_period == "month" and cfg.daily_cap == 0
    assert load_security_config({"ASHAA_BUDGET_USD": "2.5", "ASHAA_BUDGET_PERIOD": "day"}).budget_usd == 2.5
    with pytest.raises(RuntimeError, match="BUDGET_PERIOD"):
        load_security_config({"ASHAA_BUDGET_PERIOD": "week"})


# ------------------------------------------------------------------------------------------------ API integration
@pytest.fixture
def budget_api(monkeypatch, tmp_path):
    state = SimpleNamespace(calls=0, mode="model")

    def fake_handle_request(query=None, file=None, thread_id=None, confirm=None, owner=None):
        state.calls += 1
        if state.mode == "model":
            fake_llm().invoke("x")                                   # a model call inside the request
        elif state.mode == "value_error":
            raise ValueError("bad input")
        elif state.mode == "crash":
            raise RuntimeError("boom")
        return {"kind": "knowledge", "result": {"answer": "ok", "retrieved": [], "cited_sources": []}}

    monkeypatch.setattr(main, "handle_request", fake_handle_request)
    saved = (app.state.security, app.state.limits)
    ledger = tmp_path / "ledger.json"

    def configure(cap=5.0):
        cfg = SecurityConfig(per_minute=1000, per_day=100000, budget_usd=cap, ledger_path=str(ledger))
        app.state.security, app.state.limits = cfg, LimitState.from_config(cfg)
        return app.state.limits.spend

    spend = configure()
    yield SimpleNamespace(client=TestClient(app, raise_server_exceptions=False), configure=configure, state=state, spend=spend,
                          ledger=ledger)
    app.state.security, app.state.limits = saved


def ask(c):
    return c.client.post("/chat", data={"query": "hello there"})


def test_a_request_is_charged_its_actual_token_cost_and_the_ledger_is_written(budget_api):
    assert ask(budget_api).status_code == 200
    expected = cost_of({MODEL: {"input_tokens": 4000, "output_tokens": 500}})
    st = budget_api.client.get("/usage").json()
    assert st["spent_usd"] == pytest.approx(expected, abs=1e-4) and st["requests"] == 1
    assert json.loads(budget_api.ledger.read_text())["spent_usd"] == pytest.approx(expected, abs=1e-4)


def test_when_the_budget_is_used_up_the_model_is_not_called_and_the_message_is_friendly(budget_api):
    budget_api.configure(cap=0.05)                                   # below the 0.06 worst-case reservation
    r = ask(budget_api)
    assert r.status_code == 503 and "free portfolio demo" in r.json()["detail"] and int(r.headers["retry-after"]) > 0
    assert budget_api.state.calls == 0


def test_requests_stop_once_the_cap_is_reached_across_many_calls(budget_api):
    budget_api.configure(cap=0.20)
    codes = [ask(budget_api).status_code for _ in range(40)]
    assert codes.count(200) >= 5 and codes[-1] == 503
    assert budget_api.client.get("/usage").json()["spent_usd"] <= 0.20 + 1e-9   # never exceeds the cap
    n = budget_api.state.calls
    ask(budget_api)
    assert budget_api.state.calls == n                              # refused calls cost nothing


def test_a_successful_request_with_no_usage_seen_is_charged_the_floor(budget_api):
    budget_api.state.mode = "none"                                    # the fake never calls a model: tracking "failed"
    assert ask(budget_api).status_code == 200
    assert budget_api.client.get("/usage").json()["spent_usd"] == pytest.approx(budget.MIN_CHARGE_TEXT_USD)


def test_failed_requests_release_their_reservation(budget_api):
    budget_api.state.mode = "value_error"
    assert ask(budget_api).status_code == 400
    budget_api.state.mode = "crash"
    assert ask(budget_api).status_code == 500
    st = budget_api.client.get("/usage").json()
    assert st["requests"] == 2 and st["spent_usd"] < 0.01             # only the tiny overhead, not the 0.06 reservations
    budget_api.state.mode = "model"
    assert ask(budget_api).status_code == 200                         # nothing is left stuck as "in flight"


def test_file_uploads_reserve_more(budget_api):
    buf = io.BytesIO()
    Image.new("RGB", (30, 30), "white").save(buf, "PNG")
    budget_api.configure(cap=0.10)                                    # text (0.06) fits, a file (0.15) does not
    assert ask(budget_api).status_code == 200
    budget_api.configure(cap=0.10)
    r = budget_api.client.post("/chat", data={"query": "read this"}, files={"file": ("r.png", buf.getvalue(), "image/png")})
    assert r.status_code == 503


def test_usage_endpoint_needs_the_key_when_auth_is_on(budget_api):
    cfg = SecurityConfig(api_key="k" * 32, budget_usd=5, ledger_path=str(budget_api.ledger))
    app.state.security, app.state.limits = cfg, LimitState.from_config(cfg)
    assert budget_api.client.get("/usage").status_code == 401
    ok = budget_api.client.get("/usage", headers={"X-API-Key": "k" * 32})
    assert ok.status_code == 200 and ok.json()["cap_usd"] == 5


def test_budget_disabled_means_no_reservation_and_no_ledger(budget_api):
    budget_api.configure(cap=0)
    assert ask(budget_api).status_code == 200 and not budget_api.ledger.exists()
