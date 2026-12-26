"""Pipeline benchmark, stage 1: the analytics worker against a real Redis.

Run from analytics/ with Redis up and every other FinRisk process stopped (Arman's worker
and replay, your own analytics worker). The script starts its own analytics worker,
publishes ticks, waits until all metrics are out, then reports.

    python benchmarks/bench_pipeline.py --mode burst --n 3000
    python benchmarks/bench_pipeline.py --mode paced --rate 100 --n 1500

Ticks: the 300 real demo ticks (data/ticks_sample.csv), repeated to reach --n, so the work
per tick is the real mix (both options live, later the NVDA put expired). Each tick carries
sent_at_ms stamped just before XADD, like the real replay.

Latency = (stream ID of the published metric, ms) - sent_at_ms. Both are this machine's wall
clock; resolution about 1 ms.
Burst   = all ticks published at once. Reports worker capacity in ticks/s. The per-tick delays
          are queueing (later ticks wait behind earlier ones), not latency.
Paced   = ticks published at a fixed rate. Latency is meaningful only while the worker keeps
          up; 'drift_ms' (last quarter median minus first quarter median) shows if a queue grew.
NOT measured here: the backend worker, the database and the alert path (stage 2).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import redis

HERE = Path(__file__).resolve().parent
ANALYTICS = HERE.parent
sys.path.insert(0, str(HERE))
from bench_montecarlo import machine_info  # noqa: E402

RAW = HERE / "raw"
TICKS_CSV = ANALYTICS / "data" / "ticks_sample.csv"
RESET_KEYS = ("market_ticks", "portfolio_metrics", "analytics:last_tick_id")
LOG_PATH = Path(tempfile.gettempdir()) / "finrisk_bench_analytics_worker.log"


def load_real_ticks():
    with open(TICKS_CSV, newline="", encoding="utf-8") as f:
        return [(r["ticker"], r["price"], r["timestamp"]) for r in csv.DictReader(f)]


def other_processes():
    out = subprocess.run(["pgrep", "-f", "finrisk_analytics.worker|app.worker|app.replay"],
                         capture_output=True, text=True).stdout.split()
    return [p for p in out if int(p) != os.getpid()]


def start_worker():
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    log = open(LOG_PATH, "w")
    proc = subprocess.Popen([sys.executable, "-m", "finrisk_analytics.worker", "--reset"],
                            cwd=ANALYTICS, stdout=log, stderr=subprocess.STDOUT, env=env)
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"worker exited at startup, see {LOG_PATH}")
        if "Analytics worker listening" in LOG_PATH.read_text():
            return proc, log
        time.sleep(0.1)
    proc.terminate()
    sys.exit(f"worker did not start within 30 s, see {LOG_PATH}")


def stamp():
    return int(time.time() * 1000)


def publish(r, ticks, mode, rate):
    t_start = time.perf_counter()
    if mode == "burst":
        for i in range(0, len(ticks), 200):
            pipe = r.pipeline(transaction=False)
            for tk, price, ts in ticks[i:i + 200]:
                pipe.xadd("market_ticks", {"ticker": tk, "price": price,
                                           "timestamp": ts, "sent_at_ms": stamp()})
            pipe.execute()
    else:
        for i, (tk, price, ts) in enumerate(ticks):
            target = t_start + i / rate
            while True:
                gap = target - time.perf_counter()
                if gap <= 0:
                    break
                if gap > 0.0005:
                    time.sleep(gap - 0.0003)
            r.xadd("market_ticks", {"ticker": tk, "price": price,
                                    "timestamp": ts, "sent_at_ms": stamp()})
    return time.perf_counter() - t_start


def wait_for_drain(r, proc, n, idle_limit=20):
    last, last_change = -1, time.time()
    while True:
        got = r.xlen("portfolio_metrics")
        if got >= n:
            return
        if got != last:
            last, last_change = got, time.time()
        if proc.poll() is not None:
            sys.exit(f"worker died while draining ({got}/{n}), see {LOG_PATH}")
        if time.time() - last_change > idle_limit:
            sys.exit(f"no progress for {idle_limit} s ({got}/{n}), see {LOG_PATH}")
        time.sleep(0.05)


def pct(a):
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(np.max(a)), "n": int(len(a))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["burst", "paced"], required=True)
    ap.add_argument("--rate", type=float, help="ticks per second (paced mode only)")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--warmup", type=int, default=50, help="first ticks discarded")
    args = ap.parse_args()
    if args.mode == "paced" and not args.rate:
        ap.error("--rate is required in paced mode")
    if args.n < args.warmup + 20:
        ap.error("--n must be at least warmup + 20")

    stray = other_processes()
    if stray:
        sys.exit(f"stop these FinRisk processes first (PIDs {stray}); they would corrupt the run")

    r = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"),
                    port=int(os.getenv("REDIS_PORT", 6379)),
                    decode_responses=True, socket_timeout=30)
    try:
        r.ping()
    except redis.exceptions.ConnectionError:
        sys.exit("Redis is not reachable (docker compose up -d)")
    r.delete(*RESET_KEYS)

    real = load_real_ticks()
    ticks = [real[i % len(real)] for i in range(args.n)]

    proc, log = start_worker()
    try:
        publish_s = publish(r, ticks, args.mode, args.rate)
        wait_for_drain(r, proc, args.n)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    if "Traceback" in LOG_PATH.read_text():
        sys.exit(f"worker logged a traceback, see {LOG_PATH}")

    entries = r.xrange("portfolio_metrics", "-", "+")
    ids_ms = np.array([int(i.split("-")[0]) for i, _ in entries])
    sent_ms = np.array([int(f["sent_at_ms"]) for _, f in entries])
    ids_ms, delay = ids_ms[args.warmup:], (ids_ms - sent_ms)[args.warmup:]
    span_s = (ids_ms[-1] - ids_ms[0]) / 1000
    q = max(1, len(delay) // 4)

    res = {
        "mode": args.mode, "offered_ticks_per_s": args.rate, "n_ticks": args.n,
        "warmup_discarded": args.warmup, "publish_seconds": publish_s,
        "achieved_ticks_per_s": (len(ids_ms) - 1) / span_s if span_s > 0 else None,
        ("latency_ms" if args.mode == "paced" else "queueing_delay_ms"): pct(delay),
        "drift_ms": float(np.median(delay[-q:]) - np.median(delay[:q])),
        "scope": "analytics worker + real Redis only; no backend worker, DB or alerts",
        "meta": machine_info("n/a") | {"redis_version": r.info()["redis_version"]},
    }
    RAW.mkdir(exist_ok=True)
    out = RAW / f"pipeline_{args.mode}_{int(args.rate) if args.rate else 'max'}_{args.n}_{int(time.time())}.json"
    out.write_text(json.dumps(res, indent=1))

    key = "latency_ms" if args.mode == "paced" else "queueing_delay_ms"
    print(f"{args.mode} n={args.n} offered={args.rate} achieved={res['achieved_ticks_per_s']:.1f} ticks/s")
    print(f"{key}: " + "  ".join(f"{k}={v:.1f}" for k, v in res[key].items() if k != "n"))
    print(f"drift_ms={res['drift_ms']:.1f} (large positive = queue was growing)")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
