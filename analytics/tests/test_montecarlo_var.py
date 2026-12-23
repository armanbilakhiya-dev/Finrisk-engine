from datetime import date

import numpy as np
import pandas as pd
import pytest

from finrisk_analytics.greeks import call_delta
from finrisk_analytics.montecarlo import monte_carlo_var
from finrisk_analytics.risk import log_returns, parametric_var

AS_OF = "2017-12-20"
PRICES = {"AAPL": 150.0, "NVDA": 140.0}
REAL_CONFIG = {
    "portfolio_id": "PTF-TEST", "risk_free_rate": 0.02, "contract_multiplier": 100,
    "var_confidence": 0.95, "var_window_days": 250, "min_history_days": 30,
    "stocks": [{"ticker": "AAPL", "qty": 100, "cost_basis": 142.73},
               {"ticker": "NVDA", "qty": 50, "cost_basis": 143.48}],
    "options": [
        {"id": "AAPL-C150-MAR18", "underlying": "AAPL", "type": "call", "strike": 150.0,
         "expiry": "2018-03-16", "contracts": 1, "sigma": 0.23, "premium": 8.68},
        {"id": "NVDA-P140-DEC17", "underlying": "NVDA", "type": "put", "strike": 140.0,
         "expiry": "2017-12-15", "contracts": 1, "sigma": 0.35, "premium": 10.87}],
}
STOCK_ONLY = {**REAL_CONFIG, "options": []}


def make_history(n=300, seed=0, vols=(0.010, 0.015), corr=0.5):
    rng = np.random.default_rng(seed)
    cov = np.array([[vols[0] ** 2, corr * vols[0] * vols[1]],
                    [corr * vols[0] * vols[1], vols[1] ** 2]])
    rets = rng.multivariate_normal([0.0, 0.0], cov, size=n)
    idx = pd.bdate_range(end="2017-12-20", periods=n + 1)
    prices = 100.0 * np.exp(np.vstack([np.zeros((1, 2)), np.cumsum(rets, axis=0)]))
    return pd.DataFrame(prices, index=idx, columns=["AAPL", "NVDA"])


HIST = make_history()


def test_same_seed_same_result():
    a = monte_carlo_var(REAL_CONFIG, PRICES, "2017-11-20", HIST, n_paths=20_000, seed=1)
    b = monte_carlo_var(REAL_CONFIG, PRICES, "2017-11-20", HIST, n_paths=20_000, seed=1)
    c = monte_carlo_var(REAL_CONFIG, PRICES, "2017-11-20", HIST, n_paths=20_000, seed=2)
    assert a == b
    assert a["var"] != c["var"]


def test_stock_only_matches_parametric_within_2_percent():
    res = monte_carlo_var(STOCK_ONLY, PRICES, AS_OF, HIST, n_paths=400_000, seed=1)
    cov = log_returns(HIST[["AAPL", "NVDA"]]).tail(250).cov().to_numpy()
    expo = [100 * PRICES["AAPL"], 50 * PRICES["NVDA"]]
    assert res["var"] == pytest.approx(parametric_var(expo, cov, 0.95), rel=0.02)


def test_higher_confidence_means_bigger_loss():
    v95 = monte_carlo_var(REAL_CONFIG, PRICES, "2017-11-20", HIST, n_paths=50_000,
                          seed=3, confidence=0.95)["var"]
    v99 = monte_carlo_var(REAL_CONFIG, PRICES, "2017-11-20", HIST, n_paths=50_000,
                          seed=3, confidence=0.99)["var"]
    assert v99 < v95 < 0


def test_ten_day_var_scales_with_sqrt_time():
    v1 = monte_carlo_var(STOCK_ONLY, PRICES, AS_OF, HIST, n_paths=200_000, seed=3)["var"]
    v10 = monte_carlo_var(STOCK_ONLY, PRICES, AS_OF, HIST, n_paths=200_000, seed=3,
                          horizon_days=10)["var"]
    # exp() compresses the loss tail slightly at longer horizons, hence 5% not 1%
    assert v10 / v1 == pytest.approx(np.sqrt(10), rel=0.05)


def test_long_call_loses_less_than_delta_normal():
    cfg = {**REAL_CONFIG, "stocks": [], "options": [REAL_CONFIG["options"][0]]}
    res = monte_carlo_var(cfg, PRICES, AS_OF, HIST, n_paths=400_000, seed=5)
    T = (date(2018, 3, 16) - date(2017, 12, 20)).days / 365.0
    delta = call_delta(150.0, 150.0, T, 0.02, 0.23)
    cov = log_returns(HIST[["AAPL"]]).tail(250).cov().to_numpy()
    delta_normal = parametric_var([delta * 100 * 150.0], cov, 0.95)
    # convexity (gamma) outweighs one day of time decay, so the true loss is smaller
    assert delta_normal < res["var"] < 0


def test_mixed_portfolio_is_sane():
    res = monte_carlo_var(REAL_CONFIG, PRICES, "2017-11-20", HIST, n_paths=50_000, seed=7)
    assert np.isfinite(res["var"]) and np.isfinite(res["expected_shortfall"])
    assert res["expected_shortfall"] <= res["var"] < 0


def test_already_expired_option_adds_no_risk():
    expired = {"id": "X", "underlying": "AAPL", "type": "put", "strike": 150.0,
               "expiry": "2017-12-15", "contracts": 1, "sigma": 0.3, "premium": 5.0}
    with_opt = {**STOCK_ONLY, "options": [expired]}
    a = monte_carlo_var(STOCK_ONLY, PRICES, AS_OF, HIST, n_paths=20_000, seed=9)
    b = monte_carlo_var(with_opt, PRICES, AS_OF, HIST, n_paths=20_000, seed=9)
    assert a == b


def test_bad_arguments_raise_value_error():
    with pytest.raises(ValueError):
        monte_carlo_var(REAL_CONFIG, PRICES, AS_OF, HIST, n_paths=0)
    with pytest.raises(ValueError):
        monte_carlo_var(REAL_CONFIG, PRICES, AS_OF, HIST, horizon_days=0)
    with pytest.raises(ValueError):
        monte_carlo_var(REAL_CONFIG, PRICES, AS_OF, HIST, confidence=1.5)
    with pytest.raises(ValueError):
        monte_carlo_var(REAL_CONFIG, PRICES, AS_OF, HIST.drop(columns="NVDA"))

