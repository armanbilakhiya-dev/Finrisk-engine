from datetime import date

import numpy as np
import pandas as pd
import pytest

from finrisk_analytics.pricing import call_price
from finrisk_analytics.greeks import call_delta
from finrisk_analytics.risk import log_returns, parametric_var
from finrisk_analytics.portfolio import compute_metrics, load_config

AS_OF = date(2017, 7, 6)


def make_history(n=300, seed=0, end=AS_OF):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    steps = rng.normal(0, 0.01, size=(n, 2))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=idx, columns=["AAPL", "NVDA"])


def cfg(stocks=None, options=None):
    return {
        "portfolio_id": "T", "risk_free_rate": 0.02, "contract_multiplier": 100,
        "var_confidence": 0.95, "var_window_days": 250, "min_history_days": 30,
        "stocks": stocks if stocks is not None else [],
        "options": options if options is not None else [],
    }


def call_opt(expiry, strike=100.0, premium=5.0):
    return {"id": "AAPL-C", "underlying": "AAPL", "type": "call", "strike": strike,
            "expiry": expiry, "contracts": 1, "sigma": 0.25, "premium": premium}


def put_opt(expiry, strike=140.0, premium=10.0):
    return {"id": "AAPL-P", "underlying": "AAPL", "type": "put", "strike": strike,
            "expiry": expiry, "contracts": 1, "sigma": 0.25, "premium": premium}


def test_stock_pnl_and_delta_by_hand():
    c = cfg(stocks=[{"ticker": "AAPL", "qty": 100, "cost_basis": 100.0}])
    m = compute_metrics(c, {"AAPL": 110.0}, AS_OF, make_history())
    assert m["live_pnl"] == 1000.0
    assert m["total_delta"] == 100.0
    assert m["exposure"] == 11000.0
    assert m["positions"][0] == {"ticker": "AAPL", "current_price": 110.0, "position_pnl": 1000.0}


def test_option_pnl_and_delta_match_pricing_module():
    c = cfg(options=[call_opt("2018-03-16")])
    m = compute_metrics(c, {"AAPL": 105.0}, AS_OF, make_history())
    T = (date(2018, 3, 16) - AS_OF).days / 365
    px = call_price(105.0, 100.0, T, 0.02, 0.25)
    assert m["live_pnl"] == pytest.approx((px - 5.0) * 100, abs=0.01)
    assert m["total_delta"] == pytest.approx(call_delta(105.0, 100.0, T, 0.02, 0.25) * 100, abs=0.01)


def test_stock_plus_option_delta_adds_up():
    c = cfg(stocks=[{"ticker": "AAPL", "qty": 100, "cost_basis": 100.0}],
            options=[call_opt("2018-03-16")])
    m = compute_metrics(c, {"AAPL": 100.0}, AS_OF, make_history())
    T = (date(2018, 3, 16) - AS_OF).days / 365
    assert m["total_delta"] == pytest.approx(100 + 100 * call_delta(100.0, 100.0, T, 0.02, 0.25), abs=0.01)


def test_expired_otm_put_is_worthless_with_zero_delta():
    c = cfg(options=[put_opt("2017-07-05")])          # expired yesterday
    m = compute_metrics(c, {"AAPL": 190.0}, AS_OF, make_history())
    assert m["positions"][0]["current_price"] == 0.0
    assert m["live_pnl"] == -1000.0                    # lost the 10.00 premium x 100
    assert m["total_delta"] == 0.0


def test_expired_itm_call_pays_intrinsic_value():
    c = cfg(options=[call_opt("2017-07-05", strike=100.0, premium=5.0)])
    m = compute_metrics(c, {"AAPL": 130.0}, AS_OF, make_history())
    assert m["positions"][0]["current_price"] == 30.0
    assert m["live_pnl"] == (30.0 - 5.0) * 100


def test_var_matches_risk_module_for_one_stock():
    c = cfg(stocks=[{"ticker": "AAPL", "qty": 100, "cost_basis": 100.0}])
    h = make_history()
    m = compute_metrics(c, {"AAPL": 110.0}, AS_OF, h)
    rets = log_returns(h[["AAPL"]]).tail(250)
    expected = parametric_var([11000.0], rets.cov().to_numpy(), 0.95)
    assert m["var_1d"] == pytest.approx(expected, abs=0.01)
    assert m["var_1d"] < 0 and m["var_1d_historical"] < 0


def test_future_rows_never_leak_into_var():
    c = cfg(stocks=[{"ticker": "AAPL", "qty": 100, "cost_basis": 100.0}])
    h = make_history()
    future = make_history(n=60, seed=9, end=date(2017, 9, 29)).iloc[-30:] * 10   # wild fake future
    both = pd.concat([h, future])
    a = compute_metrics(c, {"AAPL": 110.0}, AS_OF, h)
    b = compute_metrics(c, {"AAPL": 110.0}, AS_OF, both)
    assert a["var_1d"] == b["var_1d"]


def test_short_history_raises():
    c = cfg(stocks=[{"ticker": "AAPL", "qty": 100, "cost_basis": 100.0}])
    with pytest.raises(ValueError, match="at least"):
        compute_metrics(c, {"AAPL": 110.0}, AS_OF, make_history(n=10))


def test_missing_history_ticker_raises():
    c = cfg(stocks=[{"ticker": "MSFT", "qty": 10, "cost_basis": 50.0}])
    with pytest.raises(ValueError, match="MSFT"):
        compute_metrics(c, {"MSFT": 60.0}, AS_OF, make_history())


def test_drawdown_tracks_peak():
    c = cfg(stocks=[{"ticker": "AAPL", "qty": 100, "cost_basis": 100.0}])
    h = make_history()
    up = compute_metrics(c, {"AAPL": 110.0}, AS_OF, h, peak_pnl=0.0)      # pnl 1000
    assert up["drawdown"] == 0.0 and up["peak_pnl"] == 1000.0
    down = compute_metrics(c, {"AAPL": 105.0}, AS_OF, h, peak_pnl=up["peak_pnl"])   # pnl 500
    assert down["drawdown"] == -500.0 and down["peak_pnl"] == 1000.0


def test_real_config_file_loads_and_runs():
    c = load_config()
    m = compute_metrics(c, {"AAPL": 142.73, "NVDA": 143.48}, AS_OF, make_history(n=300))
    assert m["portfolio_id"] == "PTF-TECH-ALPHA"
    assert len(m["positions"]) == 4
    assert abs(m["live_pnl"]) < 200          # starts near zero at the first replay prices
