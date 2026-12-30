"""Run the real page headlessly with the API calls replaced by fixed data."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import api

APP = str(Path(__file__).resolve().parents[1] / "app.py")

METRICS = {
    "event_type": "metrics_update", "portfolio_id": "PTF-TECH-ALPHA",
    "live_pnl": 8715.44, "var_1d": -945.99, "total_delta": 247.8, "exposure": 46662.28, "drawdown": 0.0,
    "positions": [
        {"ticker": "AAPL", "current_price": 179.1, "position_pnl": 3637.0},
        {"ticker": "NVDA-P140-DEC17", "current_price": 0.0, "position_pnl": -1087.0},
    ],
}
HISTORY = [
    {"portfolio_id": "PTF-TECH-ALPHA", "live_pnl": 2.0, "var_1d": -2.0, "total_delta": 1.0, "recorded_at": "2026-12-19T11:05:59+00:00"},
    {"portfolio_id": "PTF-TECH-ALPHA", "live_pnl": 1.0, "var_1d": -1.0, "total_delta": 1.0, "recorded_at": "2026-12-19T11:05:58+00:00"},
]
ALERTS = [{"event_type": "alert_triggered", "alert_id": "ALT-R1", "state": "TRIGGERED", "rule_name": "VAR_BREACH",
           "breach_value": -901.06, "threshold_value": -900.0, "timestamp": "2026-12-19T11:05:58.1+00:00"}]


def run_page(monkeypatch, metrics=METRICS, alerts=ALERTS, history=HISTORY, error=None):
    def get_metrics(_):
        if error:
            raise error
        return metrics
    monkeypatch.setattr(api, "get_metrics", get_metrics)
    monkeypatch.setattr(api, "get_history", lambda *_a, **_k: history)
    monkeypatch.setattr(api, "get_alerts", lambda: alerts)
    at = AppTest.from_file(APP, default_timeout=15)
    at.run()
    return at


def test_page_shows_kpis_and_alert(monkeypatch):
    at = run_page(monkeypatch)
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Live P&L"] == "$8,715.44"
    assert values["1-day VaR (95%)"] == "-$945.99"
    assert any("VAR_BREACH" in md.value for md in at.markdown)
    assert any(b.label == "Acknowledge" for b in at.button)


def test_page_waits_for_first_tick(monkeypatch):
    at = run_page(monkeypatch, metrics=None, history=[], alerts=[])
    assert not at.exception
    assert any("Waiting for the first tick" in i.value for i in at.info)


def test_page_survives_unreachable_api(monkeypatch):
    at = run_page(monkeypatch, error=api.ApiError("Cannot reach the API at x."))
    assert not at.exception
    assert any("Cannot reach" in e.value for e in at.error)


def test_page_says_demo_mode_when_data_is_old(monkeypatch):
    at = run_page(monkeypatch)
    assert any("Demo mode" in w.value for w in at.warning)
