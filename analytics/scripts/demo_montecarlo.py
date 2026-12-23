"""Demo: Monte Carlo VaR next to parametric and historical VaR on the real portfolio.

Run from the analytics folder:  python scripts/demo_montecarlo.py
Prints negative dollars (a loss), like the rest of the engine.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finrisk_analytics.montecarlo import monte_carlo_var
from finrisk_analytics.portfolio import _value_option, load_config, load_history
from finrisk_analytics.risk import (
    historical_var, log_returns, parametric_var, portfolio_pnl,
)

HISTORY = Path(__file__).resolve().parents[1] / "data" / "history_daily.csv"
DATES = ["2017-07-06", "2017-11-15", "2017-12-20"]   # start, put near expiry, put expired
N_PATHS = 500_000
SEED = 42


def trading_day(history, iso):
    """Last trading day on or before iso."""
    return history.index[history.index <= pd.Timestamp(iso)][-1]


def delta_vars(config, prices, as_of, hist):
    """Parametric and historical 1-day VaR, built the same way as compute_metrics."""
    mult, rate = config["contract_multiplier"], config["risk_free_rate"]
    delta_shares = {}
    for s in config["stocks"]:
        delta_shares[s["ticker"]] = delta_shares.get(s["ticker"], 0.0) + s["qty"]
    for o in config["options"]:
        _, d = _value_option(o, prices[o["underlying"]], rate, as_of)
        u = o["underlying"]
        delta_shares[u] = delta_shares.get(u, 0.0) + d * o["contracts"] * mult
    cols = list(delta_shares)
    w = [delta_shares[c] * prices[c] for c in cols]
    rets = log_returns(hist[cols]).tail(config["var_window_days"])
    conf = config["var_confidence"]
    return (parametric_var(w, rets.cov().to_numpy(), conf),
            historical_var(portfolio_pnl(rets, w), conf))


def main():
    config = load_config()
    history = load_history(HISTORY)
    tickers = {s["ticker"] for s in config["stocks"]}

    print(f"Portfolio {config['portfolio_id']}, {int(config['var_confidence'] * 100)}% VaR, "
          f"{N_PATHS:,} paths, seed {SEED}\n")
    print(f"{'as_of':<12}{'parametric':>12}{'historical':>12}{'MC 1d':>12}"
          f"{'MC ES 1d':>12}{'MC 10d':>12}{'MC secs':>9}")
    for iso in DATES:
        day = trading_day(history, iso)
        as_of = day.date()
        hist = history[history.index < day]
        prices = {t: float(history.loc[day, t]) for t in tickers}
        par, his = delta_vars(config, prices, as_of, hist)
        t0 = time.perf_counter()
        mc1 = monte_carlo_var(config, prices, as_of, hist, N_PATHS, 1, SEED)
        secs = time.perf_counter() - t0
        mc10 = monte_carlo_var(config, prices, as_of, hist, N_PATHS, 10, SEED)
        print(f"{as_of!s:<12}{par:>12,.0f}{his:>12,.0f}{mc1['var']:>12,.0f}"
              f"{mc1['expected_shortfall']:>12,.0f}{mc10['var']:>12,.0f}{secs:>9.2f}")

    day = trading_day(history, "2017-11-15")
    hist = history[history.index < day]
    prices = {t: float(history.loc[day, t]) for t in tickers}
    print(f"\nConvergence on {day.date()} (same seed, more paths):")
    print(f"{'paths':>10}{'MC 1d VaR':>12}")
    for n in (1_000, 10_000, 100_000, 1_000_000):
        v = monte_carlo_var(config, prices, day.date(), hist, n, 1, SEED)["var"]
        print(f"{n:>10,}{v:>12,.0f}")


if __name__ == "__main__":
    main()
