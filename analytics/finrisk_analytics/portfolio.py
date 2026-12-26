"""Portfolio metrics: P&L, delta, exposure, drawdown and VaR in one pure function.

No Redis, no clock. "Today" is always the date of the tick being processed
(as_of), never the computer's time, so a replay of old data behaves correctly.

Units:
  total_delta : share-equivalent delta (stock shares + option delta x contracts x multiplier)
  exposure    : net delta-equivalent dollar exposure
  var_1d      : negative dollars (parametric, normal), like the metrics schema
  drawdown    : dollars below the highest live_pnl seen so far (0 or negative)
"""
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from finrisk_analytics.pricing import call_price, put_price
from finrisk_analytics.greeks import call_delta, put_delta
from finrisk_analytics.risk import (
    log_returns, parametric_var, historical_var, portfolio_pnl,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "portfolio.json"


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_history(path):
    """Wide CSV of daily closes: date, AAPL, NVDA, ... -> DataFrame indexed by date."""
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df.sort_index()


def _as_date(x):
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return date.fromisoformat(str(x)[:10])


def _value_option(opt, spot, rate, as_of):
    """Return (option price, option delta) for one share of the underlying."""
    T = (_as_date(opt["expiry"]) - as_of).days / 365.0
    K = opt["strike"]
    if T <= 0:                                   # expired: intrinsic value, no delta
        intrinsic = max(spot - K, 0.0) if opt["type"] == "call" else max(K - spot, 0.0)
        return intrinsic, 0.0
    args = (spot, K, T, rate, opt["sigma"])
    if opt["type"] == "call":
        return call_price(*args), call_delta(*args)
    return put_price(*args), put_delta(*args)


def compute_metrics(config, prices, as_of, history, peak_pnl=0.0):
    """
    config   : dict from load_config()
    prices   : latest price per ticker, e.g. {"AAPL": 142.73, "NVDA": 143.48}
    as_of    : date (or ISO string) of the tick being processed
    history  : DataFrame of daily closes (index = dates, columns = tickers)
    peak_pnl : highest live_pnl seen so far, for drawdown
    """
    as_of = _as_date(as_of)
    mult = config["contract_multiplier"]
    rate = config["risk_free_rate"]

    positions = []
    live_pnl = 0.0
    delta_shares = {}                              # underlying -> share-equivalent delta

    for s in config["stocks"]:
        t, px = s["ticker"], prices[s["ticker"]]
        pnl = (px - s["cost_basis"]) * s["qty"]
        live_pnl += pnl
        delta_shares[t] = delta_shares.get(t, 0.0) + s["qty"]
        positions.append({"ticker": t, "current_price": round(px, 2),
                          "position_pnl": round(pnl, 2)})

    for o in config["options"]:
        u = o["underlying"]
        opx, odelta = _value_option(o, prices[u], rate, as_of)
        size = o["contracts"] * mult
        pnl = (opx - o["premium"]) * size
        live_pnl += pnl
        delta_shares[u] = delta_shares.get(u, 0.0) + odelta * size
        positions.append({"ticker": o["id"], "current_price": round(opx, 2),
                          "position_pnl": round(pnl, 2)})

    total_delta = sum(delta_shares.values())
    exposures = {t: d * prices[t] for t, d in delta_shares.items()}
    exposure = sum(exposures.values())

    # VaR: only days up to as_of are used, so future data can never leak in
    hist = history.loc[:pd.Timestamp(as_of)]
    missing = set(exposures) - set(hist.columns)
    if missing:
        raise ValueError(f"No price history for {sorted(missing)}")
    cols = list(exposures)
    window = config["var_window_days"]
    # only the newest rows matter; 10 spare cover rows dropped for a missing price
    rets = log_returns(hist[cols].tail(window + 10)).tail(window)
    if len(rets) < window:                      # many gaps or short history: use it all
        rets = log_returns(hist[cols]).tail(window)
    if len(rets) < config["min_history_days"]:
        raise ValueError(f"Need at least {config['min_history_days']} days of returns, got {len(rets)}")
    w = [exposures[c] for c in cols]
    var_param = parametric_var(w, rets.cov().to_numpy(), config["var_confidence"])
    var_hist = historical_var(portfolio_pnl(rets, w), config["var_confidence"])

    peak = max(peak_pnl, live_pnl)
    return {
        "portfolio_id": config["portfolio_id"],
        "live_pnl": round(live_pnl, 2),
        "var_1d": round(var_param, 2),
        "total_delta": round(total_delta, 2),
        "exposure": round(exposure, 2),
        "drawdown": round(live_pnl - peak, 2),
        "peak_pnl": round(peak, 2),
        "var_1d_historical": round(var_hist, 2),
        "positions": positions,
    }
