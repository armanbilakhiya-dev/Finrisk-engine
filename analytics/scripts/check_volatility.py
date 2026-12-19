"""Reality check: does our volatility match the summary table?

Reads the raw Kaggle file, computes annualised volatility per ticker with
risk.py, and prints it next to the figure from the summary file.
Run from the analytics folder:  python scripts/check_volatility.py
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finrisk_analytics.risk import log_returns, annualized_vol

SRC = Path.home() / "Downloads" / "archive" / "all_stocks_5yr.csv"
EXPECTED = {   # annualised volatility (%) from the summary file
    "AAPL": 23.16, "NVDA": 34.54, "MSFT": 22.55, "AMZN": 28.78,
    "GOOGL": 21.76, "JPM": 20.38, "XOM": 17.52,
}

df = pd.read_csv(SRC, usecols=["date", "close", "Name"])
print(f"{'ticker':<7}{'ours %':>9}{'summary %':>11}{'diff':>8}")
for t, expected in EXPECTED.items():
    s = df[df["Name"] == t].sort_values("date").set_index("date")["close"]
    if s.empty:
        print(f"{t:<7} not found in file")
        continue
    ours = annualized_vol(log_returns(s)) * 100
    print(f"{t:<7}{ours:>9.2f}{expected:>11.2f}{ours - expected:>8.2f}")
