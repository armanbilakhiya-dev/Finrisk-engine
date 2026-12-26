"""Black-Scholes Greeks (no dividends).

Units, so nothing is a surprise later:
  delta : change in option price per $1 move in the stock
  gamma : change in delta per $1 move in the stock
  vega  : change in option price per 1.00 (100 percentage points) change in sigma.
          Divide by 100 for "per 1 vol point".
  theta : change in option price per YEAR as time passes.
          Divide by 365 for "per calendar day".
"""
import math
from scipy.special import ndtr
from scipy.stats import norm

from finrisk_analytics.pricing import _d1_d2


def call_delta(S, K, T, r, sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return ndtr(d1)


def put_delta(S, K, T, r, sigma):
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return ndtr(d1) - 1.0


def gamma(S, K, T, r, sigma):
    """Same for calls and puts."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * math.sqrt(T))


def vega(S, K, T, r, sigma):
    """Same for calls and puts."""
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * math.sqrt(T)


def call_theta(S, K, T, r, sigma):
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    decay = -S * norm.pdf(d1) * sigma / (2 * math.sqrt(T))
    return decay - r * K * math.exp(-r * T) * ndtr(d2)


def put_theta(S, K, T, r, sigma):
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    decay = -S * norm.pdf(d1) * sigma / (2 * math.sqrt(T))
    return decay + r * K * math.exp(-r * T) * ndtr(-d2)
