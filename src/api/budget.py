"""Dollar budget for model spend: a hard cap on what ASHAA can cost, kept in a file so it survives restarts.

How it works
  * Every chat request runs inside LangChain's usage callback, which records the tokens of EVERY model call the
    request makes (emergency check, reranker, answer, lab extraction ...), keyed by model name.
  * Tokens are priced with PRICES_PER_M (below) and added to a running total in a small JSON ledger.
  * Before a request starts, a worst-case amount is RESERVED (RESERVE_*_USD). If spent + in-flight + reserve
    would exceed the cap, the request is refused with a friendly 503 and no model is called.
    Reserving is what stops several simultaneous requests from overshooting the cap together.
  * The cap covers a period: "month" (default, resets 00:00 UTC on the 1st), "day", or "total" (never resets).

Safety choices
  * Unknown model -> priced pessimistically (DEFAULT_PRICE). Cached-input discounts are ignored (we charge full).
  * If a successful request reported no usage at all (the callback didn't see the calls) it is charged a floor,
    so a tracking failure can't silently make the cap meaningless.
  * Query-embedding cost is not reported by the callback, so a tiny flat overhead is added per request.
  * A ledger file that exists but cannot be parsed FAILS CLOSED (budget treated as used up) rather than
    silently resetting to zero. Delete the file to reset on purpose.

This is an application-level guard. The OpenAI dashboard's hard monthly limit is the real backstop - set both.
Prices change: edit PRICES_PER_M if your models or rates differ from the numbers below.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("ashaa.api")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = ROOT / "data" / "spend_ledger.json"

# USD per 1,000,000 tokens: (input, output). Longest matching model-name prefix wins ("gpt-4o-mini" before "gpt-4o").
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
DEFAULT_PRICE = (5.00, 15.00)        # any model not listed: deliberately expensive
EMBEDDING_OVERHEAD_USD = 0.0005      # query embeddings, not reported by the usage callback
RESERVE_TEXT_USD = 0.06              # worst case held back while a text request runs (typical cost is ~0.03)
RESERVE_FILE_USD = 0.15              # lab-report upload: extra extraction + explanation calls
MIN_CHARGE_TEXT_USD = 0.02           # floor for a successful request whose usage could not be read
MIN_CHARGE_FILE_USD = 0.05


def price_for(model_name: str) -> tuple[float, float]:
    for prefix in sorted(PRICES_PER_M, key=len, reverse=True):
        if model_name.startswith(prefix):
            return PRICES_PER_M[prefix]
    return DEFAULT_PRICE


def cost_of(usage_by_model: dict[str, dict]) -> float:
    """USD for a {model_name: {"input_tokens": n, "output_tokens": m, ...}} mapping, plus the embedding overhead."""
    total = EMBEDDING_OVERHEAD_USD
    for model, usage in (usage_by_model or {}).items():
        p_in, p_out = price_for(model)
        total += usage.get("input_tokens", 0) / 1e6 * p_in + usage.get("output_tokens", 0) / 1e6 * p_out
    return total


def charge_for(usage_by_model: dict[str, dict], *, succeeded: bool, is_file: bool) -> float:
    """What to record for a finished request (see the module docstring for the floor rule)."""
    if usage_by_model:
        return cost_of(usage_by_model)
    if succeeded:   # every successful request calls at least one model, so "no usage seen" means tracking failed
        return MIN_CHARGE_FILE_USD if is_file else MIN_CHARGE_TEXT_USD
    return EMBEDDING_OVERHEAD_USD


@dataclass
class Ticket:
    reserve: float


class SpendBudget:
    def __init__(self, cap_usd: float, period: str = "month", path: Path | str | None = None, clock=time.time):
        if period not in ("day", "month", "total"):
            raise ValueError(f"budget period must be day, month or total, got {period!r}")
        self.cap, self.period, self.clock = float(cap_usd), period, clock
        self.path = Path(path) if path else DEFAULT_LEDGER
        self._lock = threading.Lock()
        self._inflight = 0.0
        self._period_key = self._current_key()
        self._spent, self._requests = 0.0, 0
        self._load()

    @property
    def enabled(self) -> bool:
        return self.cap > 0

    # ------------------------------------------------------------------ period + persistence
    def _now(self) -> datetime:
        return datetime.fromtimestamp(self.clock(), tz=timezone.utc)

    def _current_key(self) -> str:
        now = self._now()
        return {"total": "total", "month": now.strftime("%Y-%m"), "day": now.strftime("%Y-%m-%d")}[self.period]

    def _load(self) -> None:
        if not self.enabled or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("period") == self._period_key:
                self._spent, self._requests = float(data["spent_usd"]), int(data.get("requests", 0))
        except Exception:  # noqa: BLE001 - fail CLOSED: an unreadable ledger must never read as "nothing spent"
            logger.error("spend ledger %s is unreadable; treating the budget as used up until it is fixed or deleted", self.path)
            self._spent = self.cap

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"period": self._period_key, "spent_usd": round(self._spent, 6), "requests": self._requests,
                                       "cap_usd": self.cap, "updated": self._now().isoformat(timespec="seconds")}), encoding="utf-8")
            os.replace(tmp, self.path)   # atomic: a crash can't leave a half-written ledger
        except OSError as exc:
            logger.error("could not write the spend ledger (%s); spend is tracked in memory only until it can", exc)

    def _roll(self) -> None:
        key = self._current_key()
        if key != self._period_key:
            self._period_key, self._spent, self._requests = key, 0.0, 0
            self._save()

    # ------------------------------------------------------------------ use
    def begin(self, reserve_usd: float) -> Ticket | None:
        """Reserve worst-case cost for one request. None = refused (budget would be exceeded)."""
        with self._lock:
            self._roll()
            if self._spent + self._inflight + reserve_usd > self.cap:
                return None
            self._inflight += reserve_usd
            return Ticket(reserve_usd)

    def finish(self, ticket: Ticket, actual_usd: float) -> None:
        with self._lock:
            self._inflight = max(0.0, self._inflight - ticket.reserve)
            self._roll()
            self._spent += max(0.0, actual_usd)
            self._requests += 1
            self._save()

    def seconds_until_reset(self) -> int | None:
        if self.period == "total":
            return None
        now = self._now()
        if self.period == "day":
            nxt = datetime(now.year, now.month, now.day, tzinfo=timezone.utc).timestamp() + 86400
        else:
            y, m = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
            nxt = datetime(y, m, 1, tzinfo=timezone.utc).timestamp()
        return max(1, int(nxt - now.timestamp()))

    def exhausted_message(self) -> str:
        when = {"month": "this month", "day": "today", "total": "for this demo"}[self.period]
        tail = {"month": " Please come back next month.", "day": " Please come back tomorrow.", "total": ""}[self.period]
        return f"ASHAA is a free portfolio demo and its model budget {when} has been used up.{tail}"

    def status(self) -> dict:
        with self._lock:
            self._roll()
            return {"enabled": self.enabled, "period": self.period, "period_key": self._period_key, "cap_usd": self.cap,
                    "spent_usd": round(self._spent, 4), "remaining_usd": round(max(0.0, self.cap - self._spent), 4),
                    "requests": self._requests, "resets_in_seconds": self.seconds_until_reset()}


if __name__ == "__main__":   # python -m src.api.budget  -> show the current ledger
    from src.api.security import load_security_config

    c = load_security_config()
    print(json.dumps(SpendBudget(c.budget_usd, c.budget_period, c.ledger_path).status(), indent=2))
