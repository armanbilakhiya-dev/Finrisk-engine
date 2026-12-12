import math
import pytest
from finrisk_analytics.pricing import call_price, put_price, call_delta

# textbook case: S=100, K=100, T=1 year, r=5%, sigma=20%
ARGS = (100, 100, 1.0, 0.05, 0.20)


def test_call_textbook():
    assert call_price(*ARGS) == pytest.approx(10.4506, abs=1e-3)


def test_put_textbook():
    assert put_price(*ARGS) == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity():
    S, K, T, r, _ = ARGS
    lhs = call_price(*ARGS) - put_price(*ARGS)
    assert lhs == pytest.approx(S - K * math.exp(-r * T), abs=1e-9)


def test_call_delta_textbook():
    assert call_delta(*ARGS) == pytest.approx(0.6368, abs=1e-3)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        call_price(100, 100, 0, 0.05, 0.20)   # T = 0
