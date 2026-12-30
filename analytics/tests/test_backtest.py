import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, chi2

from finrisk_analytics.backtest import (
    breach_flags, kupiec_pof, christoffersen_independence, christoffersen_cc, verdict,
    rolling_var_backtest, summarize, portfolio_backtest,
)
from finrisk_analytics.portfolio import load_config


# ------------------------------------------------------------------ the statistics

def test_breach_flags_means_loss_worse_than_var():
    pnl = [-100.0, -50.0, 10.0, -300.0]
    var = [-90.0, -90.0, -90.0, -90.0]
    assert breach_flags(pnl, var).tolist() == [True, False, False, True]


def test_kupiec_is_zero_when_rate_equals_expected():
    lr, p = kupiec_pof(50, 1000, 0.05)            # exactly 5 percent
    assert lr == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(1.0)


def test_kupiec_matches_an_independent_binomial_calculation():
    x, n, p = 70, 1000, 0.05
    expected = 2 * (binom.logpmf(x, n, x / n) - binom.logpmf(x, n, p))
    lr, pval = kupiec_pof(x, n, p)
    assert lr == pytest.approx(expected, rel=1e-9)
    assert pval == pytest.approx(chi2.sf(expected, 1), rel=1e-9)
    assert pval < 0.05                              # 7 percent against 5 percent over 1,000 days is rejected


def test_kupiec_with_no_breaches_has_a_closed_form():
    n, p = 250, 0.05
    lr, _ = kupiec_pof(0, n, p)
    assert lr == pytest.approx(-2 * n * math.log(1 - p), rel=1e-12)


def test_kupiec_rejects_bad_arguments():
    with pytest.raises(ValueError):
        kupiec_pof(5, 0, 0.05)
    with pytest.raises(ValueError):
        kupiec_pof(11, 10, 0.05)
    with pytest.raises(ValueError):
        kupiec_pof(1, 10, 1.0)


def test_independence_by_hand():
    h = [0, 0, 1, 1, 0, 0, 0, 1, 0, 0]
    n00, n01, n10, n11 = 4, 2, 2, 1                 # counted by hand from consecutive pairs
    pi01, pi11 = n01 / (n00 + n01), n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_null = (n00 + n10) * math.log(1 - pi) + (n01 + n11) * math.log(pi)
    ll_alt = (n00 * math.log(1 - pi01) + n01 * math.log(pi01)
              + n10 * math.log(1 - pi11) + n11 * math.log(pi11))
    lr, p = christoffersen_independence(h)
    assert lr == pytest.approx(2 * (ll_alt - ll_null), rel=1e-12)
    assert p == pytest.approx(chi2.sf(lr, 1))


def test_independence_catches_clusters_and_accepts_scattered_breaches():
    clustered = np.zeros(200, dtype=int)
    clustered[100:110] = 1                            # ten breaches in a row
    assert christoffersen_independence(clustered)[1] < 0.01
    scattered = np.zeros(200, dtype=int)
    scattered[5::20] = 1                              # ten breaches, evenly spread
    assert christoffersen_independence(scattered)[1] > 0.05


def test_independence_is_undefined_without_breaches():
    lr, p = christoffersen_independence([0] * 50)
    assert math.isnan(lr) and math.isnan(p)


def test_conditional_coverage_is_kupiec_plus_independence():
    rng = np.random.default_rng(3)
    h = (rng.random(500) < 0.06).astype(int)
    lr_cc, p_cc = christoffersen_cc(h, 0.05)
    lr_pof, _ = kupiec_pof(int(h.sum()), len(h), 0.05)
    lr_ind, _ = christoffersen_independence(h)
    assert lr_cc == pytest.approx(lr_pof + lr_ind)
    assert p_cc == pytest.approx(chi2.sf(lr_cc, 2))


def test_verdict_words():
    assert verdict(0.2) == "not rejected"
    assert verdict(0.01) == "rejected"
    assert verdict(float("nan")) == "n/a"


# ------------------------------------------------------------ the rolling backtest

def synthetic_prices(n=1800, seed=11, vols=(0.012, 0.02), start="2014-01-02"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    steps = rng.normal(0, 1, size=(n, 2)) * np.array(vols)
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=idx, columns=["AAA", "BBB"])


def test_alignment_of_dates_and_pnl():
    px = synthetic_prices(n=60)
    bt = rolling_var_backtest(px, {"AAA": 10, "BBB": 5}, window=40, confidences=(0.95,))
    assert len(bt) == len(px) - 1 - 40
    assert bt.index[0] == px.index[41]               # first VaR issued on day 40, P&L realised on day 41
    expected = 10 * (px["AAA"].iloc[41] - px["AAA"].iloc[40]) + 5 * (px["BBB"].iloc[41] - px["BBB"].iloc[40])
    assert bt["pnl"].iloc[0] == pytest.approx(expected)
    assert (bt["parametric_95"] < 0).all() and (bt["historical_95"] < 0).all()


def test_no_look_ahead_future_prices_never_change_earlier_var():
    px = synthetic_prices(n=400)
    shares = {"AAA": 10, "BBB": 5}
    a = rolling_var_backtest(px, shares, window=100, confidences=(0.95, 0.99))
    wild = px.copy()
    wild.iloc[300:] = wild.iloc[300:] * 7.0           # rewrite the last 100 days
    b = rolling_var_backtest(wild, shares, window=100, confidences=(0.95, 0.99))
    var_cols = [c for c in a.columns if c != "pnl"]
    early = a.index <= px.index[300]                 # issued on day 299 or earlier: saw no rewritten price
    pd.testing.assert_frame_equal(a.loc[early, var_cols], b.loc[early, var_cols])
    late = a.index > px.index[301]                   # issued after the rewrite: must differ, or the test proves nothing
    assert (a.loc[late, "parametric_95"] != b.loc[late, "parametric_95"]).any()


def test_parametric_and_historical_are_calibrated_on_normal_data():
    px = synthetic_prices()
    bt = rolling_var_backtest(px, {"AAA": 100, "BBB": 50}, window=250)
    s = summarize(bt).set_index(["method", "confidence"])
    for method in ("parametric", "historical"):
        row = s.loc[(method, 0.95)]
        assert row["observations"] == len(bt)
        assert abs(row["breach_rate"] - 0.05) < 0.015
        assert row["kupiec_p"] > 0.01


def test_a_far_too_small_var_is_rejected():
    px = synthetic_prices()
    bt = rolling_var_backtest(px, {"AAA": 100, "BBB": 50}, window=250, confidences=(0.95,))
    bt["too_small_95"] = bt["parametric_95"] * 0.4   # pretend the model badly understates risk
    s = summarize(bt, confidences=(0.95,)).set_index("method")
    assert s.loc["too_small", "breach_rate"] > 0.15
    assert s.loc["too_small", "kupiec_p"] < 0.001


def test_summarize_columns_and_expected_breaches():
    px = synthetic_prices(n=400)
    bt = rolling_var_backtest(px, {"AAA": 10, "BBB": 5}, window=100)
    s = summarize(bt)
    assert set(s["method"]) == {"parametric", "historical"}
    assert set(s["confidence"]) == {0.95, 0.99}
    row = s[(s["method"] == "parametric") & (s["confidence"] == 0.99)].iloc[0]
    assert row["expected_breaches"] == pytest.approx(row["observations"] * 0.01)


def test_montecarlo_columns_and_rough_agreement_with_parametric():
    px = synthetic_prices(n=200)
    bt = rolling_var_backtest(px, {"AAA": 100, "BBB": 50}, window=100, confidences=(0.95,),
                              mc_paths=5000, mc_seed=1)
    assert "montecarlo_95" in bt.columns
    ratio = (bt["montecarlo_95"] / bt["parametric_95"]).median()
    assert 0.85 < ratio < 1.15                       # same normal model, so close apart from sampling noise


# ---------------------------------------------- the full portfolio (options) experiment

def history_ending(end, n=300, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    steps = rng.normal(0, 0.012, size=(n, 2))
    return pd.DataFrame(140 * np.exp(np.cumsum(steps, axis=0)), index=idx, columns=["AAPL", "NVDA"])


def test_portfolio_backtest_runs_across_an_option_expiry():
    config = load_config()
    h = history_ending("2017-12-22")
    bt = portfolio_backtest(config, h, "2017-12-12", "2017-12-20")   # NVDA put expires 2017-12-15 inside
    assert len(bt) == len(h.loc["2017-12-12":"2017-12-20"]) - 1
    assert {"pnl", "parametric_95", "historical_95"} <= set(bt.columns)
    assert np.isfinite(bt.to_numpy()).all()
    assert (bt["parametric_95"] < 0).all()


def test_portfolio_backtest_pnl_is_the_change_in_live_pnl():
    from finrisk_analytics.portfolio import compute_metrics
    config = load_config()
    h = history_ending("2017-12-22")
    bt = portfolio_backtest(config, h, "2017-12-12", "2017-12-14")
    d0, d1 = pd.Timestamp("2017-12-12"), pd.Timestamp("2017-12-13")
    m0 = compute_metrics(config, {t: float(h.loc[d0, t]) for t in ("AAPL", "NVDA")}, d0.date(), h.loc[:d0])
    m1 = compute_metrics(config, {t: float(h.loc[d1, t]) for t in ("AAPL", "NVDA")}, d1.date(), h.loc[:d1])
    assert bt["pnl"].iloc[0] == pytest.approx(m1["live_pnl"] - m0["live_pnl"], abs=1e-6)
    assert bt["parametric_95"].iloc[0] == pytest.approx(m0["var_1d"])


def test_portfolio_backtest_needs_two_days():
    with pytest.raises(ValueError):
        portfolio_backtest(load_config(), history_ending("2017-12-22"), "2017-12-12", "2017-12-12")
