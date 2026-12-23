"""Monte Carlo VaR by full revaluation.

Layout:
  bs_price_vec      vectorised Black-Scholes (numpy), intrinsic value if expired
  mc_pnl_kernel     pure numeric kernel: arrays and scalars in, P&L per path out
  monte_carlo_var   readable wrapper (added in the next step)

The kernel takes the standard normals z from the caller. A Rust version
with the same signature can then be compared to this one to machine precision.
"""
import numpy as np
from scipy.special import ndtr          # ndtr(x) = 0.5 * erfc(-x / sqrt(2))


def bs_price_vec(S, K, T, r, sigma, is_call):
    """Black-Scholes price, vectorised.

    S        : array (n_paths, m) of spot prices
    K, T, sigma, is_call : arrays of length m (broadcast across paths)
    r        : scalar risk-free rate
    T <= 0 means expired: the price is intrinsic value.
    """
    S = np.asarray(S, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    is_call = np.asarray(is_call, dtype=bool)

    intrinsic = np.where(is_call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    alive = T > 0
    Ts = np.where(alive, T, 1.0)         # dummy value so expired columns do not divide by zero
    sqrt_T = np.sqrt(Ts)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * Ts) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc = np.exp(-r * Ts)
    call = S * ndtr(d1) - K * disc * ndtr(d2)
    put = K * disc * ndtr(-d2) - S * ndtr(-d1)
    price = np.where(is_call, call, put)
    return np.where(alive, price, intrinsic)


def _validate(z, spots, chol, stock_qty, opt_under, opt_is_call,
              opt_strike, opt_T, opt_sigma, opt_size, opt_value0):
    n = len(spots)
    if z.ndim != 2 or z.shape[1] != n:
        raise ValueError(f"z must have shape (n_paths, {n}), got {z.shape}")
    if chol.shape != (n, n):
        raise ValueError(f"chol must have shape ({n}, {n}), got {chol.shape}")
    if len(stock_qty) != n:
        raise ValueError("stock_qty must have one entry per asset")
    m = len(opt_under)
    for name, arr in [("opt_is_call", opt_is_call), ("opt_strike", opt_strike),
                      ("opt_T", opt_T), ("opt_sigma", opt_sigma),
                      ("opt_size", opt_size), ("opt_value0", opt_value0)]:
        if len(arr) != m:
            raise ValueError(f"{name} must have length {m}, got {len(arr)}")
    if m and (opt_under.min() < 0 or opt_under.max() >= n):
        raise ValueError("opt_under holds an asset index out of range")


def mc_pnl_kernel(z, spots, chol, horizon_days, stock_qty, opt_under, opt_is_call,
                  opt_strike, opt_T, opt_sigma, opt_size, opt_value0, rate):
    """P&L per simulated path (float64, length n_paths).

    r   = sqrt(horizon_days) * L z      correlated log returns, zero mean
    S_T = S0 * exp(r)
    stocks  : qty * (S_T - S0)
    options : (BS(S_T, opt_T - horizon_days/365) - opt_value0) * opt_size
    """
    z = np.asarray(z, dtype=np.float64)
    spots = np.asarray(spots, dtype=np.float64)
    chol = np.asarray(chol, dtype=np.float64)
    stock_qty = np.asarray(stock_qty, dtype=np.float64)
    opt_under = np.asarray(opt_under, dtype=np.int64)
    opt_is_call = np.asarray(opt_is_call, dtype=bool)
    opt_strike = np.asarray(opt_strike, dtype=np.float64)
    opt_T = np.asarray(opt_T, dtype=np.float64)
    opt_sigma = np.asarray(opt_sigma, dtype=np.float64)
    opt_size = np.asarray(opt_size, dtype=np.float64)
    opt_value0 = np.asarray(opt_value0, dtype=np.float64)
    _validate(z, spots, chol, stock_qty, opt_under, opt_is_call,
              opt_strike, opt_T, opt_sigma, opt_size, opt_value0)

    r = np.sqrt(horizon_days) * (z @ chol.T)      # row i of z -> L @ z_i
    S_T = spots * np.exp(r)                       # (n_paths, n_assets)
    pnl = (S_T - spots) @ stock_qty

    if len(opt_under) > 0:
        T_new = opt_T - horizon_days / 365.0
        values = bs_price_vec(S_T[:, opt_under], opt_strike, T_new, rate,
                              opt_sigma, opt_is_call)
        pnl = pnl + (values - opt_value0) @ opt_size
    return pnl
