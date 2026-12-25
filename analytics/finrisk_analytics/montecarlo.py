"""Monte Carlo VaR by full revaluation.

Layout:
  bs_price_vec      vectorised Black-Scholes (numpy), intrinsic value if expired
  mc_pnl_kernel_numpy  pure numeric kernel (NumPy reference): arrays and scalars in, P&L out
  mc_pnl_kernel        dispatcher: Rust kernel (finrisk_rs) if built, else the NumPy one
                       (FINRISK_USE_RUST=0 forces NumPy)
  monte_carlo_var   readable wrapper

The kernel takes the standard normals z from the caller. A Rust version
with the same signature can then be compared to this one to machine precision.
"""
import os

import numpy as np
import pandas as pd
from scipy.special import ndtr          # ndtr(x) = 0.5 * erfc(-x / sqrt(2))

from finrisk_analytics.portfolio import _as_date, _value_option
from finrisk_analytics.risk import log_returns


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


def mc_pnl_kernel_numpy(z, spots, chol, horizon_days, stock_qty, opt_under, opt_is_call,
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


def _rust_module():
    """The compiled finrisk_rs module, or None if switched off or not installed.

    FINRISK_USE_RUST=0 forces the NumPy kernel. Read on every call, so tests can change it.
    """
    if os.environ.get("FINRISK_USE_RUST", "1") == "0":
        return None
    try:
        import finrisk_rs
    except ImportError:
        return None
    return finrisk_rs


def kernel_backend():
    """'rust' or 'numpy': which kernel mc_pnl_kernel would use right now."""
    return "numpy" if _rust_module() is None else "rust"


def mc_pnl_kernel(z, spots, chol, horizon_days, stock_qty, opt_under, opt_is_call,
                  opt_strike, opt_T, opt_sigma, opt_size, opt_value0, rate):
    """P&L per path. Rust kernel when available, else mc_pnl_kernel_numpy.

    Same arguments and results (to about 1e-11) either way. Inputs are converted and
    validated here before the Rust call, so the ValueErrors are the same too.
    """
    rs = _rust_module()
    if rs is None:
        return mc_pnl_kernel_numpy(z, spots, chol, horizon_days, stock_qty, opt_under,
                                   opt_is_call, opt_strike, opt_T, opt_sigma, opt_size,
                                   opt_value0, rate)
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
    return rs.mc_pnl_kernel(z, spots, chol, float(horizon_days), stock_qty, opt_under,
                            opt_is_call, opt_strike, opt_T, opt_sigma, opt_size,
                            opt_value0, float(rate))


def monte_carlo_var(config, prices, as_of, history, n_paths=100_000,
                    horizon_days=1, seed=None, confidence=None):
    """Monte Carlo VaR and expected shortfall by full revaluation.

    Same inputs as portfolio.compute_metrics, plus:
      n_paths, horizon_days, seed (None = fresh randomness), confidence
      (None = config["var_confidence"]).
    Returns negative dollars, like parametric_var. Options that have already
    expired at as_of are settled, so they carry no risk and are skipped.
    """
    conf = config["var_confidence"] if confidence is None else confidence
    if not 0.0 < conf < 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {conf}")
    if n_paths < 1:
        raise ValueError(f"n_paths must be at least 1, got {n_paths}")
    if horizon_days < 1:
        raise ValueError(f"horizon_days must be at least 1, got {horizon_days}")

    as_of = _as_date(as_of)
    mult = config["contract_multiplier"]
    rate = config["risk_free_rate"]

    stock_qty_by = {}
    for s in config["stocks"]:
        stock_qty_by[s["ticker"]] = stock_qty_by.get(s["ticker"], 0.0) + s["qty"]
    live = [o for o in config["options"] if (_as_date(o["expiry"]) - as_of).days > 0]

    assets = list(stock_qty_by)
    for o in live:
        if o["underlying"] not in assets:
            assets.append(o["underlying"])
    if not assets:
        raise ValueError("No live positions to simulate")

    # History: only days up to as_of, so future data can never leak in
    hist = history.loc[:pd.Timestamp(as_of)]
    missing = set(assets) - set(hist.columns)
    if missing:
        raise ValueError(f"No price history for {sorted(missing)}")
    rets = log_returns(hist[assets]).tail(config["var_window_days"])
    if len(rets) < config["min_history_days"]:
        raise ValueError(
            f"Need at least {config['min_history_days']} days of returns, got {len(rets)}")
    cov = rets.cov().to_numpy()
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance matrix is not positive definite "
                         "(an asset may be constant or perfectly correlated)") from exc

    spots = np.array([prices[t] for t in assets], dtype=np.float64)
    stock_qty = np.array([stock_qty_by.get(t, 0.0) for t in assets], dtype=np.float64)
    opt_under = np.array([assets.index(o["underlying"]) for o in live], dtype=np.int64)
    opt_is_call = np.array([o["type"] == "call" for o in live], dtype=bool)
    opt_strike = np.array([o["strike"] for o in live], dtype=np.float64)
    opt_T = np.array([(_as_date(o["expiry"]) - as_of).days / 365.0 for o in live],
                     dtype=np.float64)
    opt_sigma = np.array([o["sigma"] for o in live], dtype=np.float64)
    opt_size = np.array([o["contracts"] * mult for o in live], dtype=np.float64)
    opt_value0 = np.array(
        [_value_option(o, prices[o["underlying"]], rate, as_of)[0] for o in live],
        dtype=np.float64)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, len(assets)))
    pnl = mc_pnl_kernel(z, spots, chol, horizon_days, stock_qty, opt_under, opt_is_call,
                        opt_strike, opt_T, opt_sigma, opt_size, opt_value0, rate)

    var = float(np.percentile(pnl, (1.0 - conf) * 100.0))
    es = float(pnl[pnl <= var].mean())
    return {"var": var, "expected_shortfall": es, "confidence": conf,
            "horizon_days": horizon_days, "n_paths": n_paths}
