"""Per-tick cost of AnalyticsEngine.on_tick (what the worker runs per tick), plus a cProfile.

Run from analytics/:  python benchmarks/profile_on_tick.py

Feeds the real demo ticks (data/ticks_sample.csv) through on_tick: history append,
compute_metrics (log returns, covariance, option pricing, VaR). No Redis, no JSON,
no printing. A fresh engine is built per pass because the engine mutates its history.
"""
import cProfile
import csv
import io
import json
import pstats
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ANALYTICS = ROOT / "analytics"
sys.path.insert(0, str(ANALYTICS))
from finrisk_analytics.portfolio import DEFAULT_CONFIG, load_config, load_history  # noqa: E402
from finrisk_analytics.worker import DEFAULT_HISTORY, AnalyticsEngine  # noqa: E402

with open(ANALYTICS / "data" / "ticks_sample.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    missing = {"ticker", "price", "timestamp"} - set(reader.fieldnames or [])
    if missing:
        sys.exit(f"ticks_sample.csv has columns {reader.fieldnames}, missing {sorted(missing)}")
    ticks = [{"ticker": r["ticker"], "price": r["price"], "timestamp": r["timestamp"]}
             for r in reader]
print(f"{len(ticks)} ticks, {ticks[0]['timestamp']} to {ticks[-1]['timestamp']}")

config = load_config(DEFAULT_CONFIG)
history = load_history(DEFAULT_HISTORY)


def one_pass():
    engine = AnalyticsEngine(config, history)
    times = []
    for tick in ticks:
        t0 = time.perf_counter()
        engine.on_tick(tick)
        times.append(time.perf_counter() - t0)
    return times


one_pass()                                    # warm-up, discarded
ms = np.array(sum((one_pass() for _ in range(3)), [])) * 1e3
res = {"ticks_timed": int(len(ms)), "median_ms": float(np.median(ms)),
       "p95_ms": float(np.percentile(ms, 95)), "p99_ms": float(np.percentile(ms, 99)),
       "max_ms": float(ms.max()),
       "ceiling_ticks_per_s_at_median": float(1000 / np.median(ms)),
       "scope": "AnalyticsEngine.on_tick only: no Redis, no JSON, no printing"}
print(json.dumps(res, indent=1))

prof = cProfile.Profile()
prof.enable()
one_pass()
prof.disable()
buf = io.StringIO()
st = pstats.Stats(prof, stream=buf).strip_dirs()
st.sort_stats("cumulative").print_stats(20)
st.sort_stats("tottime").print_stats(10)
text = buf.getvalue()
print(text)

raw = ANALYTICS / "benchmarks" / "raw"
raw.mkdir(exist_ok=True)
(raw / "profile_on_tick.json").write_text(json.dumps(res, indent=1))
(raw / "profile_on_tick.txt").write_text(text)
