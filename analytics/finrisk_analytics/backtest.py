"""VaR backtesting: how often did the real loss beat the VaR, and is that rate believable?

Conventions
  - VaR is a NEGATIVE dollar number (as in risk.py). A "breach" is a day whose realised
    P&L is lower than that day's VaR. At confidence c the expected breach rate is p = 1 - c.
  - Every VaR number is issued with data up to day t only and is compared with the P&L of
    the NEXT day (t to t+1), so nothing from the future is ever used.
  - The statistical tests use the usual 5% significance level (reject when p-value < 0.05).

Two experiments
  rolling_var_backtest : a fixed-shares stock portfolio over the whole history (about 1,000
                         test days), parametric vs historical vs Monte Carlo, at 95% and 99%.
  portfolio_backtest   : the full portfolio with options on a short window, using the same
                         numbers the live worker publishes. Few days, so illustrative only.
"""
import math
from datetime import date

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from finrisk_analytics.risk import log_returns, parametric_var, historical_var, portfolio_pnl

ALPHA = 0.05      # significance level for the verdicts


# --------------------------------------------------------------------------- statistics

def breach_flags(pnl, var):
    """True on days when the realised P&L is worse than the VaR (both negative-number style)."""
    return np.asarray(pnl, dtype=float) < np.asarray(var, dtype=float)


def kupiec_pof(breaches, n_obs, p):
    """Kupiec proportion-of-failures test: is the breach rate equal to p?

    Returns (LR, p_value). LR is compared with a chi-square with 1 degree of freedom.
    """
    x, n = int(breaches), int(n_obs)
    if n <= 0 or not 0.0 < p < 1.0 or not 0 <= x <= n:
        raise ValueError("need n_obs > 0, 0 < p < 1 and 0 <= breaches <= n_obs")
    phat = x / n
    ll_null = xlogy(n - x, 1.0 - p) + xlogy(x, p)
    ll_alt = xlogy(n - x, 1.0 - phat) + xlogy(x, phat)
    lr = max(2.0 * (ll_alt - ll_null), 0.0)
    return float(lr), float(chi2.sf(lr, 1))


def christoffersen_independence(hits):
    """Christoffersen independence test: do breaches come in clusters?

    Compares P(breach | breach yesterday) with P(breach | no breach yesterday).
    Returns (LR, p_value), chi-square with 1 degree of freedom, or (nan, nan) when the
    sequence has no breaches (or only breaches), because the test is undefined then.
    """
    h = np.asarray(hits, dtype=int)
    if len(h) < 2:
        raise ValueError("need at least 2 observations")
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    if (n01 + n11) == 0 or (n00 + n10) == 0:
        return float("nan"), float("nan")
    n0, n1 = n00 + n01, n10 + n11
    pi01 = n01 / n0 if n0 else 0.0
    pi11 = n11 / n1 if n1 else 0.0
    pi = (n01 + n11) / (n0 + n1)
    ll_null = xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi)
    ll_alt = (xlogy(n00, 1.0 - pi01) + xlogy(n01, pi01)
              + xlogy(n10, 1.0 - pi11) + xlogy(n11, pi11))
    lr = max(2.0 * (ll_alt - ll_null), 0.0)
    return float(lr), float(chi2.sf(lr, 1))


def christoffersen_cc(hits, p):
    """Conditional coverage: right breach rate AND no clustering. LR = Kupiec + independence.

    Returns (LR, p_value), chi-square with 2 degrees of freedom (nan if independence is undefined).
    """
    h = np.asarray(hits, dtype=int)
    lr_pof, _ = kupiec_pof(int(h.sum()), len(h), p)
    lr_ind, _ = christoffersen_independence(h)
    if math.isnan(lr_ind):
        return float("nan"), float("nan")
    lr = lr_pof + lr_ind
    return float(lr), float(chi2.sf(lr, 2))


def verdict(p_value, alpha=ALPHA):
    if p_value is None or math.isnan(p_value):
        return "n/a"
    return "rejected" if p_value < alpha else "not rejected"


# ------------------------------------------------------------------ experiment 1: stocks

def _mc_var(config, prices, day, history, n_paths, seed, confidence):
    """Monte Carlo VaR through the project's own wrapper. Returns negative dollars."""
    from finrisk_analytics.montecarlo import monte_carlo_var
    result = monte_carlo_var(config, prices, day, history, n_paths=n_paths, seed=seed,
                             confidence=confidence)
    if isinstance(result, dict):
        if "var" not in result:
            raise KeyError(f"monte_carlo_var returned keys {sorted(result)}; expected 'var'")
        return float(result["var"])
    return float(result)


def rolling_var_backtest(prices, shares, window=250, confidences=(0.95, 0.99),
                         mc_paths=0, mc_seed=0):
    """Backtest parametric, historical (and optionally Monte Carlo) VaR on a fixed-shares portfolio.

    prices      : DataFrame of daily closes, one column per ticker, sorted by date
    shares      : dict ticker -> shares held, constant over the whole test
    window      : days of returns used for each VaR (the same 250 as the live system)
    confidences : VaR confidence levels
    mc_paths    : 0 = skip Monte Carlo, else number of simulated paths per VaR
    Returns a DataFrame indexed by the date the P&L is realised (t+1) with columns
    'pnl' and '<method>_<percent>' (for example 'parametric_95') holding the VaR issued on t.
    """
    tickers = list(shares)
    px = prices[tickers].astype(float)
    qty = np.array([shares[t] for t in tickers], dtype=float)
    rets = log_returns(px)                          # row k is the return INTO px.index[k + 1]
    if len(px) < window + 2:
        raise ValueError("not enough history for this window")

    config = {
        "portfolio_id": "BACKTEST", "risk_free_rate": 0.0, "contract_multiplier": 100,
        "var_confidence": 0.95, "var_window_days": window, "min_history_days": 30,
        "stocks": [{"ticker": t, "qty": shares[t], "cost_basis": float(px[t].iloc[0])} for t in tickers],
        "options": [],
    }

    rows, index = [], []
    for i in range(window, len(px) - 1):
        window_rets = rets.iloc[i - window:i]       # the `window` returns ending on day i
        w = qty * px.iloc[i].to_numpy()             # dollar exposure on day i
        cov = window_rets.cov().to_numpy()
        pnl_hist = portfolio_pnl(window_rets, w)
        row = {"pnl": float(qty @ (px.iloc[i + 1].to_numpy() - px.iloc[i].to_numpy()))}
        for c in confidences:
            tag = f"{c * 100:g}"
            row[f"parametric_{tag}"] = parametric_var(w, cov, c)
            row[f"historical_{tag}"] = historical_var(pnl_hist, c)
            if mc_paths:
                day = px.index[i]
                row[f"montecarlo_{tag}"] = _mc_var(
                    config, {t: float(px[t].iloc[i]) for t in tickers}, day.date(),
                    px.loc[:day], mc_paths, mc_seed + i, c)
        rows.append(row)
        index.append(px.index[i + 1])
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index, name="date"))


def summarize(bt, confidences=(0.95, 0.99)):
    """One row per method and confidence: breach count, rate, and the three tests."""
    out = []
    methods = sorted({c.rsplit("_", 1)[0] for c in bt.columns if c != "pnl"})
    for method in methods:
        for c in confidences:
            col = f"{method}_{c * 100:g}"
            if col not in bt.columns:
                continue
            hits = breach_flags(bt["pnl"], bt[col])
            n, x, p = len(hits), int(hits.sum()), 1.0 - c
            lr_pof, p_pof = kupiec_pof(x, n, p)
            lr_ind, p_ind = christoffersen_independence(hits)
            lr_cc, p_cc = christoffersen_cc(hits, p)
            out.append({
                "method": method, "confidence": c, "observations": n,
                "expected_breaches": n * p, "breaches": x, "breach_rate": x / n,
                "mean_var": float(bt[col].mean()),
                "kupiec_lr": lr_pof, "kupiec_p": p_pof,
                "independence_lr": lr_ind, "independence_p": p_ind,
                "cc_lr": lr_cc, "cc_p": p_cc,
            })
    return pd.DataFrame(out)


# ------------------------------------------------- experiment 2: the live portfolio

def portfolio_backtest(config, history, start, end, mc_paths=0, mc_seed=0):
    """Backtest the VaR numbers the live worker publishes, on the full portfolio with options.

    For each day t in [start, end): the VaR comes from compute_metrics (parametric 'var_1d',
    'var_1d_historical') and optionally the Monte Carlo wrapper (full revaluation); the realised
    P&L is live_pnl(t+1) - live_pnl(t) from compute_metrics. VaR is at config['var_confidence'].
    """
    from finrisk_analytics.portfolio import compute_metrics

    tickers = sorted({s["ticker"] for s in config["stocks"]} | {o["underlying"] for o in config["options"]})
    days = history.loc[pd.Timestamp(start):pd.Timestamp(end)].index
    if len(days) < 2:
        raise ValueError("need at least two trading days between start and end")

    metrics, peak = {}, 0.0
    for day in days:
        prices = {t: float(history.loc[day, t]) for t in tickers}
        m = compute_metrics(config, prices, day.date(), history.loc[:day], peak)
        peak = m["peak_pnl"]
        metrics[day] = (prices, m)

    conf = config["var_confidence"]
    tag = f"{conf * 100:g}"
    rows, index = [], []
    for k in range(len(days) - 1):
        day, nxt = days[k], days[k + 1]
        prices, m = metrics[day]
        row = {
            "pnl": metrics[nxt][1]["live_pnl"] - m["live_pnl"],
            f"parametric_{tag}": m["var_1d"],
            f"historical_{tag}": m["var_1d_historical"],
        }
        if mc_paths:
            row[f"montecarlo_{tag}"] = _mc_var(config, prices, day.date(), history.loc[:day],
                                               mc_paths, mc_seed + k, conf)
        rows.append(row)
        index.append(nxt)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index, name="date"))
