# FinRisk dashboard

A Streamlit page that polls the FinRisk REST API. It shows live P&L, VaR, delta, exposure and drawdown, a positions table, P&L and VaR history, and alerts.

![Dashboard](../docs/images/dashboard.png)

## Run with Docker

From the repo root: `docker compose up --build`, then open http://localhost:8501.

## Run without Docker

The API must already be running (see the root README). From `frontend/`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Tests: `.venv/bin/python -m pytest`

## Environment variables

| Name | Default | Used for |
|---|---|---|
| `API_URL` | `http://127.0.0.1:8000` | Where the dashboard calls the API. Compose sets `http://backend-api:8000`. |
| `PUBLIC_API_URL` | `http://localhost:8000` | The API docs link opened by your browser. |
| `PORTFOLIO_ID` | `PTF-TECH-ALPHA` | Portfolio shown at start. |

## Behaviour to know about

- After 10 seconds without a new snapshot the page says it is in demo mode.
- Threshold lines are drawn for `live_pnl` and `var_1d` rules created in the current browser session. The API has no endpoint that lists rules, so a page refresh removes the lines, while the rules stay active.
- A threshold far from the data stretches the chart's scale.
- Alerts show the latest state of each rule, not an event log.
