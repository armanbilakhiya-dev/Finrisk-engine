"""Pure functions that turn API responses into things the page can show."""
import pandas as pd

STATE_BADGE = {
    "TRIGGERED": "🔴 TRIGGERED",
    "ACKNOWLEDGED": "🟠 ACKNOWLEDGED",
    "RESOLVED": "🟢 RESOLVED",
}
_STATE_ORDER = {"TRIGGERED": 0, "ACKNOWLEDGED": 1, "RESOLVED": 2}

# key in the metrics JSON, label, formatter, st.metric delta colour
KPI_SPECS = [
    ("live_pnl", "Live P&L", "money", "normal"),
    ("var_1d", "1-day VaR (95%)", "money", "normal"),
    ("total_delta", "Total delta (shares)", "number", "off"),
    ("exposure", "Exposure", "money", "off"),
    ("drawdown", "Drawdown", "money", "normal"),
]
KPI_KEYS = [spec[0] for spec in KPI_SPECS]


def fmt_money(value):
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def fmt_number(value):
    return f"{value:,.2f}"


def kpi_cards(metrics, previous=None):
    """One dict per KPI: label, value text, change since the previous poll (or None)."""
    cards = []
    for key, label, kind, color in KPI_SPECS:
        value = metrics.get(key, 0.0)
        text = fmt_money(value) if kind == "money" else fmt_number(value)
        delta = None
        if previous is not None and key in previous:
            diff = value - previous[key]
            if abs(diff) >= 0.005:
                delta = f"{diff:+,.2f}"
        cards.append({"label": label, "value": text, "delta": delta, "delta_color": color})
    return cards


def positions_to_df(metrics):
    rows = []
    for p in metrics.get("positions", []):
        rows.append({
            "position": p["ticker"],
            "price": fmt_money(p["current_price"]),
            "P&L": fmt_money(p["position_pnl"]),
            "note": "expired, worthless" if p["current_price"] == 0 else "",
        })
    return pd.DataFrame(rows, columns=["position", "price", "P&L", "note"])


def history_to_df(rows):
    """The API returns newest first; charts need oldest first, indexed by time."""
    columns = ["live_pnl", "var_1d", "total_delta"]
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    df["recorded_at"] = pd.to_datetime(df["recorded_at"], format="ISO8601")
    return df.sort_values("recorded_at").set_index("recorded_at")[columns]


def sort_alerts(alerts):
    """Triggered first, then acknowledged, then resolved; then by rule name."""
    return sorted(alerts, key=lambda a: (_STATE_ORDER.get(a.get("state"), 3), a.get("rule_name", "")))


def short_time(timestamp):
    try:
        return pd.to_datetime(timestamp, format="ISO8601").strftime("%H:%M:%S UTC")
    except (ValueError, TypeError):
        return str(timestamp)


def break_gaps(df, max_gap_seconds=5.0):
    """Add an empty row inside every long time gap, so a chart does not draw a straight
    line across the pause between two separate replays."""
    if len(df) < 2:
        return df
    stamps = list(df.index)
    breaks = [stamps[i] - pd.Timedelta(milliseconds=1)
              for i in range(1, len(stamps))
              if (stamps[i] - stamps[i - 1]).total_seconds() > max_gap_seconds]
    if not breaks:
        return df
    empty = pd.DataFrame(float("nan"), index=pd.DatetimeIndex(breaks, name=df.index.name), columns=df.columns)
    return pd.concat([df, empty]).sort_index()


STALE_AFTER_SECONDS = 10.0
CHARTED_METRICS = ("live_pnl", "var_1d")


def data_age_seconds(rows, now):
    """Seconds between the newest stored snapshot and `now` (timezone-aware), or None."""
    if not rows:
        return None
    stamps = pd.to_datetime([r["recorded_at"] for r in rows], format="ISO8601", utc=True)
    return max((pd.Timestamp(now) - stamps.max()).total_seconds(), 0.0)


def freshness(age):
    """(is_stale, message) for the status line, or None when there is no data yet."""
    if age is None:
        return None
    if age > STALE_AFTER_SECONDS:
        return True, (f"Demo mode: no new data for {age:,.0f} s. "
                      "The replay has probably finished; these are the last values.")
    return False, f"Live: last snapshot {age:,.0f} s ago."


def with_thresholds(df, metric, rules, portfolio_id):
    """One chart's data: the metric plus a flat column for each matching rule."""
    out = df[[metric]].copy()
    for rule_id, rule in sorted(rules.items()):
        if rule["metric"] == metric and rule["portfolio_id"] == portfolio_id:
            out[f"threshold {rule_id}"] = float(rule["threshold_value"])
    return out
