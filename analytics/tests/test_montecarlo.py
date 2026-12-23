import numpy as np
import pytest

from finrisk_analytics.pricing import call_price, put_price
from finrisk_analytics.montecarlo import bs_price_vec, mc_pnl_kernel

RATE = 0.02
EMPTY_I = np.array([], dtype=np.int64)
EMPTY_F = np.array([], dtype=np.float64)
EMPTY_B = np.array([], dtype=bool)


def test_vectorised_bs_matches_scalar_functions():
    spots = np.linspace(80.0, 200.0, 25)
    for K in (90.0, 100.0, 150.0):
        for T in (0.01, 0.25, 1.0):
            for sigma in (0.1, 0.4):
                call = bs_price_vec(spots[:, None], [K], [T], RATE, [sigma], [True])[:, 0]
                put = bs_price_vec(spots[:, None], [K], [T], RATE, [sigma], [False])[:, 0]
                exp_call = [call_price(s, K, T, RATE, sigma) for s in spots]
                exp_put = [put_price(s, K, T, RATE, sigma) for s in spots]
                assert np.allclose(call, exp_call, atol=1e-9, rtol=0)
                assert np.allclose(put, exp_put, atol=1e-9, rtol=0)


def test_zero_shock_is_pure_time_decay():
    S0, K, T, sigma = 150.0, 150.0, 0.25, 0.23
    v0 = call_price(S0, K, T, RATE, sigma)
    pnl = mc_pnl_kernel(
        z=np.zeros((3, 1)), spots=np.array([S0]), chol=np.array([[0.02]]),
        horizon_days=1, stock_qty=np.array([100.0]),
        opt_under=np.array([0]), opt_is_call=np.array([True]),
        opt_strike=np.array([K]), opt_T=np.array([T]), opt_sigma=np.array([sigma]),
        opt_size=np.array([100.0]), opt_value0=np.array([v0]), rate=RATE)
    expected = (call_price(S0, K, T - 1 / 365, RATE, sigma) - v0) * 100.0
    assert np.allclose(pnl, expected, atol=1e-9, rtol=0)
    assert expected < 0                      # a long option loses value as time passes


def test_option_expiring_inside_horizon_is_intrinsic():
    S0, K, T, sigma = 140.0, 150.0, 0.5 / 365, 0.35      # expires half a day from now
    v0 = put_price(S0, K, T, RATE, sigma)
    pnl = mc_pnl_kernel(
        z=np.zeros((2, 1)), spots=np.array([S0]), chol=np.array([[0.02]]),
        horizon_days=1, stock_qty=np.array([0.0]),
        opt_under=np.array([0]), opt_is_call=np.array([False]),
        opt_strike=np.array([K]), opt_T=np.array([T]), opt_sigma=np.array([sigma]),
        opt_size=np.array([100.0]), opt_value0=np.array([v0]), rate=RATE)
    expected = ((K - S0) - v0) * 100.0       # intrinsic value of the put is 10
    assert np.allclose(pnl, expected, atol=1e-9, rtol=0)


def test_stock_only_known_answer():
    # one asset, daily vol 0.02, horizon 4 days -> r = sqrt(4) * 0.02 * z = +/- 0.04
    S0, qty = 100.0, 50.0
    pnl = mc_pnl_kernel(
        z=np.array([[1.0], [-1.0]]), spots=np.array([S0]), chol=np.array([[0.02]]),
        horizon_days=4, stock_qty=np.array([qty]),
        opt_under=EMPTY_I, opt_is_call=EMPTY_B, opt_strike=EMPTY_F, opt_T=EMPTY_F,
        opt_sigma=EMPTY_F, opt_size=EMPTY_F, opt_value0=EMPTY_F, rate=RATE)
    expected = qty * S0 * (np.exp([0.04, -0.04]) - 1.0)
    assert np.allclose(pnl, expected, atol=1e-12, rtol=0)


def test_bad_shapes_raise_value_error():
    with pytest.raises(ValueError):
        mc_pnl_kernel(
            z=np.zeros((5, 3)), spots=np.array([100.0, 50.0]), chol=np.eye(2),
            horizon_days=1, stock_qty=np.array([1.0, 1.0]),
            opt_under=EMPTY_I, opt_is_call=EMPTY_B, opt_strike=EMPTY_F, opt_T=EMPTY_F,
            opt_sigma=EMPTY_F, opt_size=EMPTY_F, opt_value0=EMPTY_F, rate=RATE)
