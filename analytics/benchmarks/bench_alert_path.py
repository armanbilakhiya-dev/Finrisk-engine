"""Pipeline benchmark, stage 2: tick -> analytics worker -> Arman's worker -> alert.

Run from analytics/ with .venv active, Redis and TimescaleDB up, the throwaway database
finrisk_bench and user bench_user created, and every other FinRisk process stopped.
This script starts BOTH workers itself and stops them at the end. It does not touch
backend/ files or the real database.

    python benchmarks/bench_alert_path.py --rate 20 --n 600

How it measures
- Ticks: the 300 real demo ticks, repeated, published at a fixed rate; sent_at_ms is
  stamped just before XADD.
- Arman's worker runs against the throwaway Postgres database.
- The real alert_rules hash is saved to /tmp, replaced by ONE rule that always breaches
  (live_pnl < 1e18, cooldown 0) so every message fires an alert, and restored at the end.
- Alert-latency PROXY = timestamp stored in the alert state (taken inside
  evaluate_portfolio_rules, after the DB insert) minus sent_at_ms. A poller catches each
  alert state as it is written; alerts are matched to metrics by order and by
  breach_value == live_pnl. This is tick -> alert evaluation, not delivery to a browser.
- metric_to_alert = alert timestamp minus the metric's stream-ID time: the share of the
  delay that belongs to Arman's worker.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psycopg2
import redis

HERE = Path(__file__).resolve().parent
ANALYTICS = HERE.parent
ROOT = ANALYTICS.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ANALYTICS))
from bench_montecarlo import machine_info  # noqa: E402
from bench_pipeline import load_real_ticks, pct, publish  # noqa: E402
from finrisk_analytics.portfolio import DEFAULT_CONFIG, load_config, load_history  # noqa: E402
from finrisk_analytics.worker import DEFAULT_HISTORY, AnalyticsEngine  # noqa: E402

RAW = HERE / "raw"
PG = dict(host="127.0.0.1", port=5433, user="bench_user", password="bench_pass",
          dbname="finrisk_bench")
RULE_ID = "BENCH-ALWAYS"
STATE_KEY = f"alert_state:{RULE_ID}"
RESET_KEYS = ("market_ticks", "portfolio_metrics", "analytics:last_tick_id", STATE_KEY)
BACKUP = Path("/tmp/finrisk_alert_rules_backup.json")
BACKEND_LOG = Path("/tmp/finrisk_bench_backend_worker.log")
ANALYTICS_LOG = Path("/tmp/finrisk_bench_analytics_worker.log")


def make_redis():
    return redis.Redis(host=os.getenv("REDIS_HOST", "localhost"),
                       port=int(os.getenv("REDIS_PORT", 6379)),
                       decode_responses=True, socket_timeout=30)


def start(cmd, cwd, env, log_path, ready_text, what):
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"{what} exited at startup, see {log_path}")
        if ready_text in log_path.read_text():
            return proc, log
        time.sleep(0.1)
    proc.terminate()
    sys.exit(f"{what} did not start within 30 s, see {log_path}")


class Poller(threading.Thread):
    """Catches every new value of the alert state key (it is overwritten per alert)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.r = make_redis()
        self.seen = []
        self.stop = threading.Event()

    def run(self):
        last = None
        while not self.stop.is_set():
            raw = self.r.get(STATE_KEY)
            if raw and raw != last:
                last = raw
                self.seen.append(raw)
            time.sleep(0.0005)


def wait_backend(n, backend, analytics, idle_limit=30):
    last, last_change = -1, time.time()
    while True:
        got = BACKEND_LOG.read_text().count("Saved & checked")
        if got >= n:
            return
        if got != last:
            last, last_change = got, time.time()
        for proc, name in ((backend, "backend worker"), (analytics, "analytics worker")):
            if proc.poll() is not None:
                sys.exit(f"{name} died while draining ({got}/{n}), see /tmp/finrisk_bench_*.log")
        if time.time() - last_change > idle_limit:
            sys.exit(f"no progress for {idle_limit} s ({got}/{n}), see {BACKEND_LOG}")
        time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, required=True, help="ticks per second")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=50, help="first metrics discarded")
    args = ap.parse_args()
    if args.n < args.warmup + 20:
        ap.error("--n must be at least warmup + 20")

    stray = subprocess.run(["pgrep", "-f", "finrisk_analytics.worker|app.worker|app.replay|uvicorn"],
                           capture_output=True, text=True).stdout.split()
    stray = [p for p in stray if int(p) != os.getpid()]
    if stray:
        sys.exit(f"stop these FinRisk processes first (PIDs {stray}); they would corrupt the run")

    r = make_redis()
    try:
        r.ping()
    except redis.exceptions.ConnectionError:
        sys.exit("Redis is not reachable (docker compose up -d)")
    try:
        pg = psycopg2.connect(**PG)
    except psycopg2.OperationalError as exc:
        sys.exit(f"cannot connect to throwaway DB finrisk_bench as bench_user: {exc}")
    pg.autocommit = True
    cur = pg.cursor()
    cur.execute("DROP TABLE IF EXISTS metrics_history;")   # Arman's worker recreates it

    real = load_real_ticks()
    ticks = [real[i % len(real)] for i in range(args.n)]
    first = {"ticker": real[0][0], "price": real[0][1], "timestamp": real[0][2]}
    engine = AnalyticsEngine(load_config(DEFAULT_CONFIG), load_history(DEFAULT_HISTORY))
    portfolio_id = engine.on_tick(first)["portfolio_id"]
    rule = {"rule_id": RULE_ID, "portfolio_id": portfolio_id, "rule_name": "bench always breaches",
            "metric": "live_pnl", "operator": "lt", "threshold_value": 1e18,
            "cooldown_seconds": 0}

    saved = r.hgetall("alert_rules")
    BACKUP.write_text(json.dumps(saved))
    r.delete("alert_rules", *RESET_KEYS)

    env = dict(os.environ, PYTHONUNBUFFERED="1", POSTGRES_USER=PG["user"],
               POSTGRES_PASSWORD=PG["password"], POSTGRES_DB=PG["dbname"])
    procs, poller = [], None
    try:
        backend, blog = start([sys.executable, "-m", "app.worker"], ROOT / "backend", env,
                              BACKEND_LOG, "Worker listening", "backend worker")
        procs.append((backend, blog))
        analytics, alog = start([sys.executable, "-m", "finrisk_analytics.worker", "--reset"],
                                ANALYTICS, env, ANALYTICS_LOG, "Analytics worker listening",
                                "analytics worker")
        procs.append((analytics, alog))
        r.hset("alert_rules", RULE_ID, json.dumps(rule))
        poller = Poller()
        poller.start()
        publish_s = publish(r, ticks, "paced", args.rate)
        wait_backend(args.n, backend, analytics)
        time.sleep(0.3)
    finally:
        if poller:
            poller.stop.set()
            poller.join(2)
        for proc, log in procs:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
        r.delete("alert_rules", STATE_KEY)
        if saved:
            r.hset("alert_rules", mapping=saved)

    for path in (BACKEND_LOG, ANALYTICS_LOG):
        if "Traceback" in path.read_text():
            sys.exit(f"a worker logged a traceback, see {path}")

    entries = r.xrange("portfolio_metrics", "-", "+")
    ids_ms = np.array([int(i.split("-")[0]) for i, _ in entries])
    sent = np.array([int(f["sent_at_ms"]) for _, f in entries])
    pnl = np.array([json.loads(f["payload"])["live_pnl"] for _, f in entries])

    alerts = []
    for raw in poller.seen:
        a = json.loads(raw)
        if a.get("state") == "TRIGGERED":
            ts_ms = datetime.fromisoformat(a["timestamp"]).timestamp() * 1000
            alerts.append((ts_ms, a["breach_value"]))
    pairs, j = [], 0
    for ts_ms, bv in alerts:
        k = j
        while k < len(pnl) and abs(pnl[k] - bv) > 1e-9 * max(1.0, abs(bv)):
            k += 1
        if k == len(pnl):
            continue                                       # could not match this alert
        pairs.append((k, ts_ms))
        j = k + 1

    idx = np.array([k for k, _ in pairs])
    ats = np.array([t for _, t in pairs])
    keep = idx >= args.warmup
    idx, ats = idx[keep], ats[keep]
    t2a = ats - sent[idx]
    m2a = ats - ids_ms[idx]
    q = max(1, len(t2a) // 4)
    backend_rate = (idx[-1] - idx[0]) / ((ats[-1] - ats[0]) / 1000) if len(idx) > 1 else None

    cur.execute("SELECT count(*) FROM metrics_history;")
    rows = cur.fetchone()[0]
    pg.close()

    res = {"offered_ticks_per_s": args.rate, "n_ticks": args.n, "warmup_discarded": args.warmup,
           "publish_seconds": publish_s, "alerts_observed": len(alerts),
           "alerts_matched": len(pairs), "metrics_total": len(pnl), "db_rows": rows,
           "backend_throughput_msgs_per_s": backend_rate,
           "tick_to_alert_ms": pct(t2a), "metric_to_alert_ms": pct(m2a),
           "drift_ms": float(np.median(t2a[-q:]) - np.median(t2a[:q])),
           "rule": "one rule, always breaches, cooldown 0; real alert_rules restored afterwards",
           "scope": "tick -> analytics worker -> Arman's worker (throwaway DB) -> alert "
                    "evaluation; NOT delivery to a browser",
           "meta": machine_info("n/a")}
    RAW.mkdir(exist_ok=True)
    out = RAW / f"alertpath_{int(args.rate)}_{args.n}_{int(time.time())}.json"
    out.write_text(json.dumps(res, indent=1))

    print(f"offered={args.rate} ticks/s n={args.n}  alerts matched {len(pairs)}/{len(pnl)} "
          f"(observed {len(alerts)})  db rows {rows}")
    print(f"backend throughput during run: {backend_rate:.1f} msgs/s" if backend_rate else "")
    for key in ("tick_to_alert_ms", "metric_to_alert_ms"):
        print(f"{key}: " + "  ".join(f"{k}={v:.1f}" for k, v in res[key].items() if k != "n"))
    print(f"drift_ms={res['drift_ms']:.1f} (large positive = a queue was growing)")
    if len(pairs) < 0.95 * len(pnl):
        print("WARNING: fewer than 95% of alerts matched; treat these latencies as indicative only")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
