"""Build the daily price history the analytics worker uses for volatility and VaR.

Output: analytics/data/history_daily.csv  ->  date,AAPL,NVDA  (one row per trading day)
The worker only uses rows BEFORE the first replayed tick, then adds new ticks as
they arrive, so it never sees the future.
Run from anywhere:  python analytics/scripts/prepare_history.py
"""
import sys
from pathlib import Path
import pandas as pd

SRC = Path.home() / "Downloads" / "archive" / "all_stocks_5yr.csv"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analytics" / "data" / "history_daily.csv"
TICKERS = ["AAPL", "NVDA"]   # keep in sync with config/portfolio.json

df = pd.read_csv(SRC, usecols=["date", "close", "Name"])
df = df[df["Name"].isin(TICKERS)].dropna(subset=["close"])
df = df[df["close"] > 0]

wide = df.pivot(index="date", columns="Name", values="close")[TICKERS].sort_index()
missing = wide.isna().sum()
if missing.any():
    sys.exit(f"Gaps in the data, fix before continuing:\n{missing}")

OUT.parent.mkdir(parents=True, exist_ok=True)
wide.round(2).to_csv(OUT)
print(wide.head(3).to_string())
print(len(wide), "days ->", OUT, f"({OUT.stat().st_size / 1024:.0f} KB)")
