"""Cost of save_metrics_snapshot (Arman's: new connection per call) in isolation.

Runs against a THROWAWAY database (finrisk_bench), so the real metrics_history is untouched.
Run from analytics/ with .venv active and every other FinRisk process stopped.
Measures Postgres only: no Redis, no alert evaluation (those are in stage 2).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["POSTGRES_DB"] = "finrisk_bench"          # must be set before the first connect
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(HERE))
from app.db import get_db_connection, init_db, save_metrics_snapshot  # noqa: E402
from app.schemas import PortfolioMetricsUpdate  # noqa: E402
from bench_montecarlo import machine_info  # noqa: E402

N = 300
metrics = PortfolioMetricsUpdate(event_type="metrics_update", portfolio_id="BENCH",
                                 live_pnl=1.0, var_1d=-700.0, total_delta=0.5,
                                 positions=[], exposure=0.0, drawdown=0.0)
INSERT = ("INSERT INTO metrics_history (portfolio_id, live_pnl, var_1d, total_delta) "
          "VALUES (%s, %s, %s, %s);")
ROW = (metrics.portfolio_id, metrics.live_pnl, metrics.var_1d, metrics.total_delta)


def timed(fn, n=N, warmup=20):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1e3)
    a = np.array(t)
    return {"n": n, "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "max_ms": float(a.max()), "calls_per_s_at_mean": float(1000 / a.mean())}


def connect_close():
    get_db_connection().close()


init_db()
res = {"connect_close": timed(connect_close),
       "save_metrics_snapshot (new connection per call)": timed(lambda: save_metrics_snapshot(metrics))}

conn = get_db_connection()
cur = conn.cursor()


def persistent_insert_commit():
    cur.execute(INSERT, ROW)
    conn.commit()


res["comparison: one open connection, insert + commit"] = timed(persistent_insert_commit)
cur.execute("SELECT count(*) FROM metrics_history;")
rows = cur.fetchone()[0]
cur.close()
conn.close()

out = {"results": res, "rows_in_bench_db": rows, "expected_rows": 2 * (N + 20),
       "scope": "Postgres only (throwaway DB finrisk_bench); no Redis, no alert evaluation",
       "meta": machine_info("n/a")}
(HERE / "raw").mkdir(exist_ok=True)
(HERE / "raw" / "db_save_cost.json").write_text(json.dumps(out, indent=1))

print(f"{'case':<52}{'mean':>8}{'p50':>8}{'p95':>8}{'p99':>8}{'max':>8}{'calls/s':>10}   (ms)")
for name, r in res.items():
    print(f"{name:<52}{r['mean_ms']:>8.2f}{r['p50_ms']:>8.2f}{r['p95_ms']:>8.2f}"
          f"{r['p99_ms']:>8.2f}{r['max_ms']:>8.2f}{r['calls_per_s_at_mean']:>10.0f}")
print(f"rows in bench db: {rows} (expected {2 * (N + 20)})")
