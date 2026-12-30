import pandas as pd
import pytest

import shaping

METRICS = {
    "live_pnl": 1000.0, "var_1d": -850.5, "total_delta": 231.76, "exposure": 46662.28, "drawdown": -120.0,
    "positions": [
        {"ticker": "AAPL", "current_price": 179.1, "position_pnl": 3637.0},
        {"ticker": "NVDA-P140-DEC17", "current_price": 0.0, "position_pnl": -1087.0},
    ],
}


def test_money_formatting():
    assert shaping.fmt_money(1234.5) == "$1,234.50"
    assert shaping.fmt_money(-873.64) == "-$873.64"


def test_kpi_cards_without_previous_have_no_delta():
    cards = shaping.kpi_cards(METRICS)
    assert [c["label"] for c in cards][:2] == ["Live P&L", "1-day VaR (95%)"]
    assert cards[0]["value"] == "$1,000.00" and cards[1]["value"] == "-$850.50"
    assert all(c["delta"] is None for c in cards)


def test_kpi_cards_show_change_since_previous_poll():
    previous = {"live_pnl": 900.0, "var_1d": -850.5, "total_delta": 231.76, "exposure": 46000.0, "drawdown": -120.0}
    cards = {c["label"]: c for c in shaping.kpi_cards(METRICS, previous)}
    assert cards["Live P&L"]["delta"] == "+100.00"
    assert cards["1-day VaR (95%)"]["delta"] is None          # unchanged, so no arrow
    assert cards["Exposure"]["delta"] == "+662.28"


def test_missing_new_fields_default_to_zero():
    cards = shaping.kpi_cards({"live_pnl": 1.0, "var_1d": -1.0, "total_delta": 1.0, "positions": []})
    assert {c["label"]: c["value"] for c in cards}["Drawdown"] == "$0.00"


def test_positions_table_flags_expired_option():
    df = shaping.positions_to_df(METRICS)
    assert list(df["position"]) == ["AAPL", "NVDA-P140-DEC17"]
    assert df.loc[1, "note"] != "" and df.loc[0, "note"] == ""


def test_history_is_reversed_to_oldest_first():
    rows = [  # the API returns newest first
        {"live_pnl": 3.0, "var_1d": -3.0, "total_delta": 1.0, "recorded_at": "2026-12-19T11:05:58.830685+00:00"},
        {"live_pnl": 2.0, "var_1d": -2.0, "total_delta": 1.0, "recorded_at": "2026-12-19T11:05:58.693909+00:00"},
        {"live_pnl": 1.0, "var_1d": -1.0, "total_delta": 1.0, "recorded_at": "2026-12-19T11:05:58.438698+00:00"},
    ]
    df = shaping.history_to_df(rows)
    assert list(df["live_pnl"]) == [1.0, 2.0, 3.0]
    assert df.index.is_monotonic_increasing


def test_empty_history_gives_empty_frame():
    assert shaping.history_to_df([]).empty


def test_alerts_sorted_triggered_first():
    alerts = [
        {"state": "RESOLVED", "rule_name": "A"},
        {"state": "TRIGGERED", "rule_name": "B"},
        {"state": "ACKNOWLEDGED", "rule_name": "C"},
    ]
    assert [a["state"] for a in shaping.sort_alerts(alerts)] == ["TRIGGERED", "ACKNOWLEDGED", "RESOLVED"]


def test_short_time_formats_and_tolerates_junk():
    assert shaping.short_time("2026-12-19T11:05:58.830685+00:00") == "11:05:58 UTC"
    assert shaping.short_time("not a time") == "not a time"


def test_positions_table_formats_money_with_separators():
    df = shaping.positions_to_df({"positions": [
        {"ticker": "A", "current_price": 159.54, "position_pnl": 1681.0},
        {"ticker": "B", "current_price": 0.0, "position_pnl": -1087.0},
    ]})
    assert list(df["price"]) == ["$159.54", "$0.00"]
    assert list(df["P&L"]) == ["$1,681.00", "-$1,087.00"]


def test_break_gaps_separates_two_runs():
    idx = pd.to_datetime(["2026-12-19T11:00:00Z", "2026-12-19T11:00:01Z", "2026-12-19T11:10:00Z", "2026-12-19T11:10:01Z"])
    df = pd.DataFrame({"live_pnl": [1.0, 2.0, 3.0, 4.0], "var_1d": [-1.0, -2.0, -3.0, -4.0],
                       "total_delta": [1.0] * 4}, index=idx)
    out = shaping.break_gaps(df)
    assert len(out) == 5
    assert out["live_pnl"].isna().sum() == 1                      # exactly one empty row, inside the gap
    assert out.index.is_monotonic_increasing
    assert out["live_pnl"].dropna().tolist() == [1.0, 2.0, 3.0, 4.0]


def test_break_gaps_leaves_a_continuous_run_alone():
    idx = pd.to_datetime(["2026-12-19T11:00:00Z", "2026-12-19T11:00:01Z", "2026-12-19T11:00:02Z"])
    df = pd.DataFrame({"live_pnl": [1.0, 2.0, 3.0], "var_1d": [-1.0, -2.0, -3.0], "total_delta": [1.0] * 3}, index=idx)
    assert shaping.break_gaps(df).equals(df)
    assert len(shaping.break_gaps(df.iloc[:1])) == 1


def test_data_age_uses_the_newest_row():
    rows = [{"recorded_at": "2026-12-19T11:00:00+00:00"}, {"recorded_at": "2026-12-19T11:00:05+00:00"}]
    now = pd.Timestamp("2026-12-19T11:00:08Z")
    assert shaping.data_age_seconds(rows, now) == pytest.approx(3.0)
    assert shaping.data_age_seconds([], now) is None


def test_freshness_switches_to_demo_mode_after_the_limit():
    assert shaping.freshness(None) is None
    assert shaping.freshness(shaping.STALE_AFTER_SECONDS)[0] is False
    stale, text = shaping.freshness(shaping.STALE_AFTER_SECONDS + 1)
    assert stale and "Demo mode" in text


def test_thresholds_only_for_the_same_metric_and_portfolio():
    df = pd.DataFrame({"live_pnl": [1.0, 2.0], "var_1d": [-1.0, -2.0]})
    rules = {
        "R1": {"metric": "var_1d", "portfolio_id": "P", "threshold_value": -500},
        "R2": {"metric": "var_1d", "portfolio_id": "OTHER", "threshold_value": -900},
        "R3": {"metric": "exposure", "portfolio_id": "P", "threshold_value": 1},
    }
    out = shaping.with_thresholds(df, "var_1d", rules, "P")
    assert list(out.columns) == ["var_1d", "threshold R1"]
    assert out["threshold R1"].tolist() == [-500.0, -500.0]
    assert list(shaping.with_thresholds(df, "live_pnl", rules, "P").columns) == ["live_pnl"]
