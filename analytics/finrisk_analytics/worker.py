"""Analytics worker: market_ticks in, portfolio metrics out.

Reads price ticks from the Redis stream `market_ticks`, keeps a daily price
history, calls compute_metrics() and publishes the result in the format the
backend expects:

  SET  portfolio:<id>:metrics     the metrics JSON (what the REST API serves)
  XADD portfolio_metrics          payload=<metrics JSON>, plus sent_at_ms,
                                  peak_pnl, var_1d_historical as extra fields

Run from the analytics folder:  python -m finrisk_analytics.worker
"""
import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import pandas as pd
import redis

from finrisk_analytics.portfolio import compute_metrics, load_config, load_history, DEFAULT_CONFIG

DEFAULT_HISTORY = Path(__file__).resolve().parents[1] / "data" / "history_daily.csv"
TICKS_STREAM = "market_ticks"
METRICS_STREAM = "portfolio_metrics"
LAST_KEY = "analytics:last_tick_id"     # newest tick we already published metrics for
SCHEMA_FIELDS = ("portfolio_id", "live_pnl", "var_1d", "total_delta", "exposure", "drawdown", "positions")


def get_redis_client():
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        decode_responses=True,
        socket_timeout=30,      # must be longer than the 5 s XREAD block below
    )


class AnalyticsEngine:
    """Holds the state (prices, history, peak P&L). No Redis in here, so it is easy to test."""

    def __init__(self, config, history):
        self.config = config
        self.tickers = sorted({s["ticker"] for s in config["stocks"]} |
                              {o["underlying"] for o in config["options"]})
        missing = set(self.tickers) - set(history.columns)
        if missing:
            raise ValueError(f"History file has no prices for {sorted(missing)}")
        self.full_history = history
        self.history = None          # set at the first tick
        self.prices = {}
        self.peak_pnl = 0.0

    def on_tick(self, tick):
        """tick: dict with ticker, price, timestamp. Returns a metrics dict, or None if ignored."""
        ticker = tick["ticker"]
        if ticker not in self.tickers:
            return None
        day = date.fromisoformat(tick["timestamp"][:10])
        price = float(tick["price"])

        if self.history is None:
            # first tick: warm up with days BEFORE it, so the future is never visible
            self.history = self.full_history[self.full_history.index < pd.Timestamp(day)].copy()
            self.prices = {t: float(self.history[t].iloc[-1]) for t in self.tickers}

        self.history.loc[pd.Timestamp(day), ticker] = price
        self.prices[ticker] = price

        m = compute_metrics(self.config, self.prices, day, self.history, self.peak_pnl)
        self.peak_pnl = m["peak_pnl"]
        return m


def to_payload(m):
    body = {"event_type": "metrics_update"}
    body.update({k: m[k] for k in SCHEMA_FIELDS})
    return json.dumps(body)


def publish(client, m, sent_at_ms):
    payload = to_payload(m)
    client.set(f"portfolio:{m['portfolio_id']}:metrics", payload)
    client.xadd(METRICS_STREAM, {
        "payload": payload,
        "sent_at_ms": str(sent_at_ms),
        "peak_pnl": str(m["peak_pnl"]),
        "var_1d_historical": str(m["var_1d_historical"]),
    })


def _id_tuple(stream_id):
    ms, seq = stream_id.split("-")
    return int(ms), int(seq)


def process_messages(client, engine, messages, done_id=None):
    """Handle a batch of (msg_id, fields). Returns the id of the last message seen.

    Ticks at or before done_id were already published in an earlier run: they
    still update the engine's state (so a restart rebuilds it) but are not
    published again, which avoids duplicate rows downstream.
    """
    done = _id_tuple(done_id) if done_id else (-1, -1)
    last = None
    for msg_id, data in messages:
        m = engine.on_tick(data)
        if m is not None and _id_tuple(msg_id) > done:
            publish(client, m, int(data.get("sent_at_ms", time.time() * 1000)))
            client.set(LAST_KEY, msg_id)
            print(f"Published [{msg_id}] {data['ticker']} | PnL {m['live_pnl']} | VaR {m['var_1d']}")
        last = msg_id
    return last


def run(client, engine, stream=TICKS_STREAM):
    done_id = client.get(LAST_KEY)
    last_id = "0-0"
    print(f"Analytics worker listening on {stream} (already published up to {done_id or 'nothing'})...")
    try:
        while True:
            try:
                resp = client.xread({stream: last_id}, count=100, block=5000)
            except redis.exceptions.TimeoutError:
                continue            # idle, not an error
            if not resp:
                continue
            for _, messages in resp:
                last_id = process_messages(client, engine, messages, done_id) or last_id
    except KeyboardInterrupt:
        print("Analytics worker stopped.")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--history", default=str(DEFAULT_HISTORY))
    p.add_argument("--reset", action="store_true", help="forget which ticks were already published")
    args = p.parse_args()

    client = get_redis_client()
    if args.reset:
        client.delete(LAST_KEY)
    engine = AnalyticsEngine(load_config(args.config), load_history(args.history))
    try:
        run(client, engine)
    finally:
        client.close()


if __name__ == "__main__":
    main()
