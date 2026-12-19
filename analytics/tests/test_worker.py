import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finrisk_analytics.worker import (
    AnalyticsEngine, to_payload, publish, process_messages, LAST_KEY,
)

CONFIG = {
    "portfolio_id": "PTF-TEST", "risk_free_rate": 0.02, "contract_multiplier": 100,
    "var_confidence": 0.95, "var_window_days": 250, "min_history_days": 30,
    "stocks": [{"ticker": "AAPL", "qty": 100, "cost_basis": 100.0},
               {"ticker": "NVDA", "qty": 50, "cost_basis": 50.0}],
    "options": [],
}


def history(n=300, end="2017-07-10"):
    """Daily closes ending on `end`; the tail (after 2017-07-05) plays the role of 'the future'."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range(end=end, periods=n)
    steps = rng.normal(0, 0.01, size=(n, 2))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=idx, columns=["AAPL", "NVDA"])


def tick(ticker, price, day="2017-07-06"):
    return {"ticker": ticker, "price": str(price), "timestamp": f"{day}T21:00:00.000Z",
            "sent_at_ms": "1700000000000"}


class FakeRedis:
    def __init__(self):
        self.kv, self.streams = {}, []

    def set(self, k, v): self.kv[k] = v
    def get(self, k): return self.kv.get(k)
    def xadd(self, name, fields): self.streams.append((name, fields))


def test_future_rows_are_removed_at_first_tick():
    e = AnalyticsEngine(CONFIG, history())
    e.on_tick(tick("AAPL", 101.0))
    assert e.history.index.max() == pd.Timestamp("2017-07-06")      # no 07-07 ... 07-10 rows


def test_prices_seeded_from_last_close_before_first_tick():
    h = history()
    e = AnalyticsEngine(CONFIG, h)
    m = e.on_tick(tick("AAPL", 101.0))
    expected_nvda = float(h.loc[h.index < "2017-07-06", "NVDA"].iloc[-1])
    assert e.prices["NVDA"] == pytest.approx(expected_nvda)
    assert m["positions"][0]["current_price"] == 101.0              # AAPL is the new tick


def test_metrics_follow_the_ticks():
    e = AnalyticsEngine(CONFIG, history())
    m1 = e.on_tick(tick("AAPL", 110.0))
    m2 = e.on_tick(tick("NVDA", 40.0))
    aapl_pnl = (110.0 - 100.0) * 100
    nvda_pnl = (40.0 - 50.0) * 50
    assert m2["live_pnl"] == pytest.approx(aapl_pnl + nvda_pnl, abs=0.01)
    assert m2["total_delta"] == 150.0
    assert m1["live_pnl"] != m2["live_pnl"]


def test_unknown_ticker_is_ignored():
    e = AnalyticsEngine(CONFIG, history())
    assert e.on_tick(tick("TSLA", 300.0)) is None


def test_missing_history_column_raises():
    cfg = dict(CONFIG, stocks=[{"ticker": "MSFT", "qty": 1, "cost_basis": 1.0}])
    with pytest.raises(ValueError, match="MSFT"):
        AnalyticsEngine(cfg, history())


def test_drawdown_state_persists_between_ticks():
    e = AnalyticsEngine(CONFIG, history())
    e.on_tick(tick("AAPL", 120.0))                  # pnl up, new peak
    m = e.on_tick(tick("AAPL", 105.0))              # pnl falls
    assert m["drawdown"] < 0
    assert m["peak_pnl"] > m["live_pnl"]


def test_publish_writes_key_and_stream_in_backends_format():
    e = AnalyticsEngine(CONFIG, history())
    m = e.on_tick(tick("AAPL", 101.0))
    r = FakeRedis()
    publish(r, m, 1700000000000)
    assert "portfolio:PTF-TEST:metrics" in r.kv
    name, fields = r.streams[0]
    assert name == "portfolio_metrics"
    assert set(fields) >= {"payload", "sent_at_ms"}
    assert json.loads(fields["payload"]) == json.loads(r.kv["portfolio:PTF-TEST:metrics"])
    assert fields["sent_at_ms"] == "1700000000000"


def test_payload_validates_against_backend_schema():
    backend = Path(__file__).resolve().parents[2] / "backend"
    sys.path.insert(0, str(backend))
    schemas = pytest.importorskip("app.schemas")
    e = AnalyticsEngine(CONFIG, history())
    m = e.on_tick(tick("AAPL", 101.0))
    parsed = schemas.PortfolioMetricsUpdate.model_validate_json(to_payload(m))
    assert parsed.portfolio_id == "PTF-TEST"
    assert parsed.exposure == m["exposure"]


def test_restart_rebuilds_state_without_publishing_twice():
    msgs = [("1000-0", tick("AAPL", 101.0, "2017-07-06")),
            ("1001-0", tick("NVDA", 51.0, "2017-07-06")),
            ("1002-0", tick("AAPL", 102.0, "2017-07-07"))]
    r = FakeRedis()
    process_messages(r, AnalyticsEngine(CONFIG, history()), msgs[:2])
    assert len(r.streams) == 2 and r.kv[LAST_KEY] == "1001-0"

    # "restart": a new engine sees the whole stream again, told what was already published
    r2_engine = AnalyticsEngine(CONFIG, history())
    process_messages(r, r2_engine, msgs, done_id=r.kv[LAST_KEY])
    assert len(r.streams) == 3                      # only the third tick was new
    assert r2_engine.prices["NVDA"] == 51.0         # state was rebuilt from the old ticks
