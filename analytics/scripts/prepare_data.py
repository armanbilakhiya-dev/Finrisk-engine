import sys
from pathlib import Path
import pandas as pd

SRC = Path.home() / "Downloads" / "archive" / "all_stocks_5yr.csv"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analytics" / "data" / "ticks_sample.csv"
TICKERS = ["AAPL", "NVDA"]   # same tickers as the backend's positions

df = pd.read_csv(SRC)
missing = {"date", "close", "Name"} - set(df.columns)
if missing:
    sys.exit(f"Unexpected header, missing {missing}. Found: {list(df.columns)}")

df = df[df["Name"].isin(TICKERS)].dropna(subset=["close"])
df = df[df["close"] > 0]   # PriceTick requires price > 0

ticks = pd.DataFrame({
    "ticker": df["Name"],
    "price": df["close"].round(2),
    # daily data has no time of day, so use 21:00 UTC (about the US close)
    "timestamp": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%dT21:00:00.000Z"),
}).sort_values(["timestamp", "ticker"]).tail(300)

# validate against Arman's real model, without editing it
sys.path.insert(0, str(ROOT / "backend"))
from app.schemas import PriceTick
for row in ticks.to_dict("records"):
    PriceTick(**row, sent_at_ms=0)

ticks.to_csv(OUT, index=False)
print(ticks.head(3).to_string(index=False))
print(len(ticks), "rows valid ->", OUT)
