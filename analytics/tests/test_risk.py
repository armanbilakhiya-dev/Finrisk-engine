import numpy as np
import pandas as pd
import pytest
from finrisk_analytics.risk import (
    log_returns, annualized_vol, rolling_vol, correlation_matrix,
    parametric_var, portfolio_pnl, historical_var,
)


def test_log_returns_by_hand():
    r = log_returns(pd.Series([100.0, 110.0, 99.0]))
    assert r.iloc[0] == pytest.approx(np.log(1.1))
    assert r.iloc[1] == pytest.approx(np.log(0.9))
    assert len(r) == 2


def test_annualized_vol_recovers_known_sigma():
    rng = np.random.default_rng(0)
    daily = rng.normal(0.0, 0.02, size=200_000)           # true daily sigma = 2%
    assert annualized_vol(daily) == pytest.approx(0.02 * np.sqrt(252), rel=0.01)


def test_rolling_vol_shape_and_last_value():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.01, size=300))
    rv = rolling_vol(r, window=60)
    assert len(rv) == 300
    assert rv.iloc[:59].isna().all()
    assert rv.iloc[-1] == pytest.approx(annualized_vol(r.iloc[-60:]))


def test_correlation_perfect_and_opposite():
    base = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    df = pd.DataFrame({"A": base, "B": 2 * base, "C": -base})
    c = correlation_matrix(df)
    assert c.loc["A", "B"] == pytest.approx(1.0)
    assert c.loc["A", "C"] == pytest.approx(-1.0)


def test_parametric_var_single_asset_by_hand():
    # $1,000,000 with 1% daily sigma at 95%: -1.644854 * 10,000
    v = parametric_var([1_000_000], [[0.01 ** 2]], confidence=0.95)
    assert v == pytest.approx(-16448.54, abs=1.0)


def test_parametric_var_diversification():
    one = parametric_var([1_000_000], [[0.01 ** 2]])
    # two identical assets, perfectly correlated: no diversification, VaRs add
    full = parametric_var([1e6, 1e6], [[1e-4, 1e-4], [1e-4, 1e-4]])
    assert full == pytest.approx(2 * one, rel=1e-9)
    # uncorrelated: VaR grows only by sqrt(2)
    none = parametric_var([1e6, 1e6], [[1e-4, 0.0], [0.0, 1e-4]])
    assert none == pytest.approx(np.sqrt(2) * one, rel=1e-9)


def test_parametric_var_scales_with_horizon():
    one = parametric_var([1e6], [[1e-4]], horizon_days=1)
    ten = parametric_var([1e6], [[1e-4]], horizon_days=10)
    assert ten == pytest.approx(np.sqrt(10) * one)


def test_historical_var_by_hand():
    pnl = np.arange(-50, 50)            # -50 ... 49, 100 days
    assert historical_var(pnl, 0.95) == pytest.approx(-45.05)


def test_portfolio_pnl_uses_exposures():
    rets = pd.DataFrame({"A": [np.log(1.10)], "B": [np.log(0.90)]})
    pnl = portfolio_pnl(rets, [1000.0, 500.0])
    assert pnl[0] == pytest.approx(1000 * 0.10 + 500 * -0.10)


def test_historical_and_parametric_agree_on_normal_data():
    rng = np.random.default_rng(2)
    r = pd.DataFrame({"A": rng.normal(0, 0.01, size=100_000)})
    exposures = [1_000_000.0]
    hist = historical_var(portfolio_pnl(r, exposures), 0.95)
    para = parametric_var(exposures, r.cov().to_numpy(), 0.95)
    assert hist == pytest.approx(para, rel=0.03)
