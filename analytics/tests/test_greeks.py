import pytest
from finrisk_analytics.pricing import call_price, put_price
from finrisk_analytics.greeks import (
    call_delta, put_delta, gamma, vega, call_theta, put_theta,
)

# textbook case: S=100, K=100, T=1 year, r=5%, sigma=20%
ARGS = (100, 100, 1.0, 0.05, 0.20)


def test_call_delta_textbook():
    assert call_delta(*ARGS) == pytest.approx(0.6368, abs=1e-3)


def test_put_delta_textbook():
    assert put_delta(*ARGS) == pytest.approx(-0.3632, abs=1e-3)


def test_gamma_textbook():
    assert gamma(*ARGS) == pytest.approx(0.018762, abs=1e-5)


def test_vega_textbook():
    assert vega(*ARGS) == pytest.approx(37.524, abs=1e-2)


def test_call_theta_textbook():
    assert call_theta(*ARGS) == pytest.approx(-6.414, abs=1e-2)


def test_put_theta_textbook():
    assert put_theta(*ARGS) == pytest.approx(-1.658, abs=1e-2)


def test_delta_put_call_relationship():
    # call delta - put delta = 1 (no dividends)
    assert call_delta(*ARGS) - put_delta(*ARGS) == pytest.approx(1.0, abs=1e-12)


# Cross-check against the prices: a Greek is a slope, so nudge one input
# and measure how the price changes. Catches formula typos the textbook
# numbers alone might hide.
H = 1e-4


def _central(f, i, args):
    up = list(args); dn = list(args)
    up[i] += H; dn[i] -= H
    return (f(*up) - f(*dn)) / (2 * H)


@pytest.mark.parametrize("S", [80, 100, 120])
def test_deltas_match_price_slope(S):
    a = (S, 100, 0.5, 0.03, 0.25)
    assert call_delta(*a) == pytest.approx(_central(call_price, 0, a), abs=1e-5)
    assert put_delta(*a) == pytest.approx(_central(put_price, 0, a), abs=1e-5)


@pytest.mark.parametrize("S", [80, 100, 120])
def test_gamma_matches_delta_slope(S):
    a = (S, 100, 0.5, 0.03, 0.25)
    assert gamma(*a) == pytest.approx(_central(call_delta, 0, a), abs=1e-5)


@pytest.mark.parametrize("S", [80, 100, 120])
def test_vega_matches_price_slope(S):
    a = (S, 100, 0.5, 0.03, 0.25)
    assert vega(*a) == pytest.approx(_central(call_price, 4, a), abs=1e-4)
    assert vega(*a) == pytest.approx(_central(put_price, 4, a), abs=1e-4)


@pytest.mark.parametrize("S", [80, 100, 120])
def test_theta_matches_price_decay(S):
    a = (S, 100, 0.5, 0.03, 0.25)
    # theta is the change as time passes, so it is minus the slope in T
    assert call_theta(*a) == pytest.approx(-_central(call_price, 2, a), abs=1e-4)
    assert put_theta(*a) == pytest.approx(-_central(put_price, 2, a), abs=1e-4)
