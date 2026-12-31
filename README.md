# FinRisk Engine

[![analytics](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/analytics.yml/badge.svg?branch=main)](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/analytics.yml)
[![frontend](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/frontend.yml/badge.svg?branch=main)](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/frontend.yml)
[![backend](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/backend.yml/badge.svg?branch=main)](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/backend.yml)
[![docker](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/armanbilakhiya-dev/Finrisk-engine/actions/workflows/docker.yml)

A two-person streaming portfolio risk system. A replay service publishes historical daily prices to Redis Streams, an analytics worker computes live P&L, Greeks and Value-at-Risk, a backend stores history and evaluates alert rules, and a Streamlit dashboard shows the result.

![Dashboard](docs/images/dashboard.png)

## Architecture

```mermaid
flowchart LR
    R[Replay] -->|market_ticks| S1[(Redis stream)]
    S1 --> A[Analytics worker]
    A -->|portfolio_metrics| S2[(Redis stream)]
    S2 --> W[Backend worker<br/>alert rules]
    W --> DB[(TimescaleDB)]
    W --> RS[(Redis state)]
    DB --> API[FastAPI]
    RS --> API
    API --> D[Streamlit dashboard]
    D -->|rules, acknowledge| API
```

## Quick start

Needs Docker with Compose. Tested from a fresh clone on Ubuntu.

```bash
git clone https://github.com/armanbilakhiya-dev/Finrisk-engine.git
cd Finrisk-engine
docker compose up --build
```

- Dashboard: http://localhost:8501
- API health: http://localhost:8000/health

To use your own database password, run `cp .env.example .env` and edit it before the first start.

**Try an alert.** In the dashboard sidebar, create a rule with metric `live_pnl`, operator `gt`, threshold `-1000000`, and press **Create rule**. It fires on the next tick. Then press **Acknowledge** under Alerts.

The replay runs once: 300 ticks, one per second, about 5 minutes. To start again with an empty database:

```bash
docker compose down -v
docker compose up
```

`down -v` deletes the stored history.

## What it computes

- Black-Scholes option prices and Greeks (delta, gamma, vega, theta), without dividends.
- Live P&L, delta-equivalent exposure, total delta and drawdown.
- Annualized and rolling volatility, and correlation.
- 1-day 95% VaR, parametric and historical.
- Monte Carlo VaR, as a library function. The live pipeline does not call it.

The portfolio is defined in `config/portfolio.json`: AAPL and NVDA stock, one AAPL call and one NVDA put. Prices come from the Kaggle dataset `camnugent/sandp500`.

## Measured results

Measured on 25 and 26 December 2026 on one Dell Latitude E5470 (i5-6200U, 2 cores, 4 threads). Publisher, workers, Redis and Postgres all ran on that machine.

| What | Result |
|---|---|
| Rust vs NumPy Monte Carlo kernel, 1,000,000 paths, identical inputs | 2.1x faster |
| Rust with its own normals (4 threads) vs NumPy | 4.5x faster |
| Analytics worker capacity | about 259 ticks/s |
| Tick-to-metric p95 at 150 and 200 ticks/s | 5 ms and 4 ms |
| End-to-end sustained rate | about 189 ticks/s |
| Tick-to-alert-evaluation p95 at 180 ticks/s | 24 ms |

Caveats:

- Mostly single runs on one laptop. Do not treat the numbers as typical of other hardware.
- Alert latency is measured to rule evaluation, not to a browser, with a rule that fires on every message.
- The Rust factors apply to the Monte Carlo kernel only, not to the pipeline.

Method and full tables: [`analytics/benchmarks/RESULTS.md`](analytics/benchmarks/RESULTS.md).

Two changes moved the end-to-end rate from about 28 ticks/s to about 189: a Postgres connection pool in the backend (to about 159), then a faster analytics calculation.

## VaR backtest

1-day VaR on 100 AAPL and 50 NVDA over 1,008 test days (February 2014 to February 2018), 250-day window.

- At 95%, parametric, historical and Monte Carlo VaR were not rejected by the Kupiec test.
- At 99%, parametric and Monte Carlo VaR were rejected (17 breaches, 10.1 expected, p = 0.046). Historical VaR was not (15 breaches).

Full tables and limits: [`analytics/backtests/RESULTS.md`](analytics/backtests/RESULTS.md). Run it with `python analytics/scripts/run_backtest.py` in the analytics environment.

## Design decisions

- **Caller-supplied normals.** The Rust kernel can take the same random numbers as NumPy, so the two are compared directly (maximum difference 6.9e-12 over 100,000 paths in the benchmark run).
- **Rust is optional.** Without `finrisk_rs`, or with `FINRISK_USE_RUST=0`, the NumPy kernel is used.
- **No look-ahead.** "Today" is the tick date, and price history is cut off there.
- **Expiry is handled.** Expired options are valued at intrinsic value with zero delta. The NVDA put expires inside the replay on purpose.

## Tests

On 31 December 2026: analytics 132 passed, frontend 27 passed, backend 3 passed.

With the virtual environments below set up, run `python -m pytest` inside `analytics/`, `frontend/` or `backend/`.

## Running without Docker for the Python services

Redis and TimescaleDB still run in Docker. Python 3.14.4 was used locally.

```bash
cp .env.example .env
docker compose up -d redis timescaledb

python3 -m venv analytics/.venv
analytics/.venv/bin/pip install -r analytics/requirements-dev.txt
python3 -m venv backend/venv
backend/venv/bin/pip install -r backend/requirements.txt pytest httpx
python3 -m venv frontend/.venv
frontend/.venv/bin/pip install -r frontend/requirements.txt
```

Then start each service in its own terminal, from the repo root. In every terminal, first run `set -a; source .env; set +a`.

```bash
cd backend && venv/bin/python -m uvicorn app.main:app
cd backend && venv/bin/python -m app.worker
cd analytics && .venv/bin/python -m finrisk_analytics.worker
cd frontend && .venv/bin/python -m streamlit run app.py
cd backend && venv/bin/python -m app.replay --csv ../analytics/data/ticks_sample.csv --delay 0.2
```

To build the Rust kernel locally, see [`analytics/rust/README.md`](analytics/rust/README.md).

## Known limits

- `GET /alerts` shows only the latest state per rule, not an event log. Alerts can flap when a value hovers around a threshold, and a resolved alert can trigger again on the next tick.
- History timestamps are wall-clock time, not market dates. The history table has no exposure or drawdown columns.
- The backend worker reads its stream from the beginning on every start, so a restart duplicates history rows.
- The analytics worker exits if Redis is unreachable when it starts.
- Windows has not been tested.
- The seeded Rust generator was tested only for mean, variance and one quantile. Negative or very large seeds are untested.
- Monte Carlo and the parametric VaR agree only for stock-only portfolios, apart from option convexity.

## Credits

- Arman Bilakhiya ([armanbilakhiya-dev](https://github.com/armanbilakhiya-dev)): replay, API, storage, alert lifecycle, backend services and the database connection pool.
- Moksh Kharwa ([Moksh-Kharwa-1](https://github.com/Moksh-Kharwa-1)): pricing and risk analytics, Rust kernel, benchmarks, dashboard and the analytics speed-up.

## Licence

The code is under the [MIT License](LICENSE). The licence does not cover the Kaggle price data.
