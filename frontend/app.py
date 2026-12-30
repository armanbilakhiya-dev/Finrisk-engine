"""FinRisk dashboard. Run with:  streamlit run app.py"""
import os
from datetime import datetime, timezone

import streamlit as st

import api
import shaping

st.set_page_config(page_title="FinRisk Dashboard", page_icon="📈", layout="wide")
# smaller KPI numbers so large dollar values are not cut off on narrow windows
st.markdown("<style>[data-testid='stMetricValue']{font-size:1.7rem}</style>", unsafe_allow_html=True)
st.title("FinRisk Engine")
st.caption("Live portfolio risk, read from the FinRisk REST API by polling.")

METRICS = ["var_1d", "live_pnl", "total_delta", "exposure", "drawdown"]
OPERATORS = ["lt", "lte", "gt", "gte"]

with st.sidebar:
    st.header("Settings")
    portfolio_id = st.text_input("Portfolio id", value=api.default_portfolio())
    refresh = st.slider("Refresh every (seconds)", 1, 10, 1)
    history_points = st.slider("History points", 50, 500, 200, step=50)
    # api.base_url() is an internal Docker name, so the browser link needs its own address
    public_api = os.getenv("PUBLIC_API_URL", "http://localhost:8000").rstrip("/")
    st.markdown(f"[API docs]({public_api}/docs)")

    st.header("New alert rule")
    with st.form("rule_form"):
        rule_id = st.text_input("Rule id", value="R1")
        rule_name = st.text_input("Rule name", value="VAR_BREACH")
        metric = st.selectbox("Metric", METRICS)
        operator = st.selectbox("Operator", OPERATORS)
        threshold = st.number_input("Threshold", value=-900.0, step=50.0)
        cooldown = st.number_input("Cooldown (seconds)", min_value=0, value=60, step=5)
        submitted = st.form_submit_button("Create rule")
    if submitted:
        rule = {
            "rule_id": rule_id, "portfolio_id": portfolio_id, "rule_name": rule_name,
            "metric": metric, "operator": operator,
            "threshold_value": float(threshold), "cooldown_seconds": int(cooldown),
        }
        try:
            ok, message = api.post_rule(rule)
            (st.success if ok else st.error)(message)
            if ok:      # the API has no GET /rules, so remember them for this browser session
                st.session_state.setdefault("rules", {})[rule_id] = rule
        except api.ApiError as exc:
            st.error(str(exc))


def render_alerts(alerts):
    st.subheader("Alerts")
    if not alerts:
        st.caption("No alert has fired yet. Create a rule in the sidebar, then run a replay.")
        return
    for alert in shaping.sort_alerts(alerts):
        c_state, c_text, c_time, c_button = st.columns([2, 4, 2, 2])
        c_state.markdown(shaping.STATE_BADGE.get(alert["state"], alert["state"]))
        c_text.write(
            f"**{alert['rule_name']}**: {shaping.fmt_number(alert['breach_value'])} "
            f"vs threshold {shaping.fmt_number(alert['threshold_value'])}"
        )
        c_time.caption(shaping.short_time(alert["timestamp"]))
        if alert["state"] == "TRIGGERED" and c_button.button("Acknowledge", key=f"ack_{alert['alert_id']}"):
            try:
                ok, message = api.acknowledge(alert["alert_id"])
                st.toast(message, icon="✅" if ok else "⚠️")
            except api.ApiError as exc:
                st.toast(str(exc), icon="⚠️")


def render_live(portfolio_id, history_points):
    try:
        metrics = api.get_metrics(portfolio_id)
        history = api.get_history(portfolio_id, limit=history_points)
        alerts = api.get_alerts()
    except api.ApiError as exc:
        st.error(f"{exc} Retrying...")
        return

    st.caption(f"Last poll {datetime.now():%H:%M:%S}")
    status = shaping.freshness(shaping.data_age_seconds(history, datetime.now(timezone.utc)))
    if status:
        stale, text = status
        (st.warning if stale else st.caption)(text)
    if metrics is None:
        st.info("Waiting for the first tick. Start the analytics worker, then the replay.")
    else:
        previous = st.session_state.get("prev_metrics")
        for column, card in zip(st.columns(len(shaping.KPI_SPECS)), shaping.kpi_cards(metrics, previous)):
            column.metric(card["label"], card["value"], card["delta"], delta_color=card["delta_color"])
        st.session_state["prev_metrics"] = {k: metrics.get(k, 0.0) for k in shaping.KPI_KEYS}

        st.subheader("Positions")
        st.dataframe(shaping.positions_to_df(metrics), hide_index=True)

    df = shaping.break_gaps(shaping.history_to_df(history))
    if not df.empty:
        left, right = st.columns(2)
        left.subheader("P&L history")
        rules = st.session_state.get("rules", {})
        left.line_chart(shaping.with_thresholds(df, "live_pnl", rules, portfolio_id))
        right.subheader("1-day VaR history")
        right.line_chart(shaping.with_thresholds(df, "var_1d", rules, portfolio_id))
        st.caption("The x-axis is the wall-clock time each snapshot was stored, not the market date. "
                   "Threshold lines cover only rules created in this browser session.")

    render_alerts(alerts)


if hasattr(st, "fragment"):
    live_panel = st.fragment(run_every=refresh)(render_live)      # re-runs on its own, widgets stay put
else:
    st.warning("Streamlit 1.37 or newer is needed for auto-refresh. Use the button to refresh.")
    st.button("Refresh")
    live_panel = render_live

live_panel(portfolio_id, history_points)
