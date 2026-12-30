"""Run the VaR backtests on the real price history and write analytics/backtests/RESULTS.md.

From the repo root, with the analytics environment active:
    python analytics/scripts/run_backtest.py              # full run (about a minute with Monte Carlo)
    python analytics/scripts/run_backtest.py --no-mc      # skip Monte Carlo, a few seconds
Every number in RESULTS.md is produced by this script; nothing is typed by hand.
"""
import argparse
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analytics"))

from finrisk_analytics.backtest import (   # noqa: E402
    rolling_var_backtest, portfolio_backtest, summarize, verdict, ALPHA,
)
from finrisk_analytics.portfolio import load_config, load_history, DEFAULT_CONFIG   # noqa: E402

HISTORY = ROOT / "analytics" / "data" / "history_daily.csv"
OUT_DIR = ROOT / "analytics" / "backtests"


def _p(value):
    if value is None or pd.isna(value):
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _money(value):
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


def table(summary):
    head = ("| Method | Confidence | Days | Expected breaches | Breaches | Breach rate | Mean VaR "
            "| Kupiec p | Coverage | Independence p | Clustering |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = []
    for r in summary.itertuples():
        rows.append(
            f"| {r.method} | {r.confidence:.0%} | {r.observations} | {r.expected_breaches:.1f} | {r.breaches} "
            f"| {r.breach_rate:.2%} | {_money(r.mean_var)} | {_p(r.kupiec_p)} | {verdict(r.kupiec_p)} "
            f"| {_p(r.independence_p)} | {verdict(r.independence_p)} |")
    return head + "\n".join(rows) + "\n"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def mc_backend():
    try:
        from finrisk_analytics.montecarlo import kernel_backend
        return kernel_backend()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mc-paths", type=int, default=20_000, help="Monte Carlo paths per VaR (default 20000)")
    ap.add_argument("--no-mc", action="store_true", help="skip Monte Carlo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--demo-start", default="2017-07-06")
    ap.add_argument("--demo-end", default="2018-02-07")
    ap.add_argument("--out", default=str(OUT_DIR / "RESULTS.md"))
    ap.add_argument("--save-daily", action="store_true", help="also write the daily VaR/P&L tables as CSV")
    args = ap.parse_args()
    mc_paths = 0 if args.no_mc else args.mc_paths

    config = load_config(DEFAULT_CONFIG)
    history = load_history(HISTORY)
    shares = {s["ticker"]: s["qty"] for s in config["stocks"]}
    window = config["var_window_days"]

    print("Experiment 1: stock portfolio over the whole history ...", flush=True)
    bt1 = rolling_var_backtest(history, shares, window=window, mc_paths=mc_paths, mc_seed=args.seed)
    s1 = summarize(bt1)

    print("Experiment 2: live portfolio with options on the replay window ...", flush=True)
    bt2 = portfolio_backtest(config, history, args.demo_start, args.demo_end,
                             mc_paths=mc_paths, mc_seed=args.seed)
    s2 = summarize(bt2, confidences=(config["var_confidence"],))

    if args.save_daily:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        bt1.to_csv(OUT_DIR / "daily_stocks.csv")
        bt2.to_csv(OUT_DIR / "daily_portfolio.csv")

    md = f"""# VaR backtest results

Generated {datetime.now():%Y-%m-%d %H:%M} by `analytics/scripts/run_backtest.py` at commit {git_commit()}.
Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}.
Monte Carlo: {"skipped" if not mc_paths else f"{mc_paths:,} paths per VaR, seed base {args.seed}, kernel backend {mc_backend()}"}.

## How to read this

- A breach is a day whose real P&L was worse than that day's VaR. At 95% confidence about 5% of days should be breaches; at 99%, about 1%.
- Every VaR uses only the {window} trading days up to the day it is issued and is compared with the next day's P&L, so nothing from the future is used.
- Kupiec test: is the breach rate consistent with the expected rate? Independence test (Christoffersen): do breaches come in clusters instead of being scattered?
- "rejected" means the p-value is below {ALPHA}. "not rejected" means the data does not contradict the model, which is weaker than proving it right.

## Experiment 1: fixed-shares stock portfolio, whole history

Portfolio: {", ".join(f"{q} {t}" for t, q in shares.items())} (shares held constant, no options).
Test days: {len(bt1)}, from {bt1.index[0]:%Y-%m-%d} to {bt1.index[-1]:%Y-%m-%d}.

{table(s1)}
## Experiment 2: the live portfolio with options, replay window

This is the VaR the live worker publishes (parametric `var_1d`, historical `var_1d_historical`{", and Monte Carlo with full option revaluation" if mc_paths else ""}), on the full portfolio including the two options.
Test days: {len(bt2)}, from {bt2.index[0]:%Y-%m-%d} to {bt2.index[-1]:%Y-%m-%d}. With so few days the tests have little power, so treat this as an illustration, not evidence.

{table(s2)}
## Limits

- Two stocks over about five years. The 99% rows expect only about 10 breaches, so their tests are weak.
- Both stocks rose strongly in this period. VaR here assumes zero average return, so a strong uptrend can make the VaR look more cautious than it is.
- The VaR models use a plain 250-day window with constant volatility and, for parametric and Monte Carlo, normal returns. Real returns have fatter tails.
- Experiment 2 prices the options with the fixed volatilities in `config/portfolio.json`, not with market quotes.
- Data: Kaggle S&P 500 daily closes (2013 to 2018), as in the rest of the project.
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
