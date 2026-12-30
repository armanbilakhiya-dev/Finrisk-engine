# VaR backtest results

Generated 2026-12-30 20:05 by `analytics/scripts/run_backtest.py` at commit a6aa2e9.
Python 3.14.4, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1.
Monte Carlo: 20,000 paths per VaR, seed base 0, kernel backend rust.

## How to read this

- A breach is a day whose real P&L was worse than that day's VaR. At 95% confidence about 5% of days should be breaches; at 99%, about 1%.
- Every VaR uses only the 250 trading days up to the day it is issued and is compared with the next day's P&L, so nothing from the future is used.
- Kupiec test: is the breach rate consistent with the expected rate? Independence test (Christoffersen): do breaches come in clusters instead of being scattered?
- "rejected" means the p-value is below 0.05. "not rejected" means the data does not contradict the model, which is weaker than proving it right.

## Experiment 1: fixed-shares stock portfolio, whole history

Portfolio: 100 AAPL, 50 NVDA (shares held constant, no options).
Test days: 1008, from 2014-02-07 to 2018-02-07.

| Method | Confidence | Days | Expected breaches | Breaches | Breach rate | Mean VaR | Kupiec p | Coverage | Independence p | Clustering |
|---|---|---|---|---|---|---|---|---|---|---|
| historical | 95% | 1008 | 50.4 | 56 | 5.56% | -$315 | 0.426 | not rejected | 0.945 | not rejected |
| historical | 99% | 1008 | 10.1 | 15 | 1.49% | -$557 | 0.146 | not rejected | 0.501 | not rejected |
| montecarlo | 95% | 1008 | 50.4 | 44 | 4.37% | -$356 | 0.345 | not rejected | 0.450 | not rejected |
| montecarlo | 99% | 1008 | 10.1 | 17 | 1.69% | -$501 | 0.046 | rejected | 0.287 | not rejected |
| parametric | 95% | 1008 | 50.4 | 43 | 4.27% | -$361 | 0.273 | not rejected | 0.408 | not rejected |
| parametric | 99% | 1008 | 10.1 | 17 | 1.69% | -$511 | 0.046 | rejected | 0.287 | not rejected |

## Experiment 2: the live portfolio with options, replay window

This is the VaR the live worker publishes (parametric `var_1d`, historical `var_1d_historical`, and Monte Carlo with full option revaluation), on the full portfolio including the two options.
Test days: 149, from 2017-07-07 to 2018-02-07. With so few days the tests have little power, so treat this as an illustration, not evidence.

| Method | Confidence | Days | Expected breaches | Breaches | Breach rate | Mean VaR | Kupiec p | Coverage | Independence p | Clustering |
|---|---|---|---|---|---|---|---|---|---|---|
| historical | 95% | 149 | 7.5 | 8 | 5.37% | -$668 | 0.838 | not rejected | 0.427 | not rejected |
| montecarlo | 95% | 149 | 7.5 | 6 | 4.03% | -$749 | 0.573 | not rejected | 0.217 | not rejected |
| parametric | 95% | 149 | 7.5 | 5 | 3.36% | -$768 | 0.329 | not rejected | 0.138 | not rejected |

## Limits

- Two stocks over about five years. The 99% rows expect only about 10 breaches, so their tests are weak.
- Both stocks rose strongly in this period. VaR here assumes zero average return, so a strong uptrend can make the VaR look more cautious than it is.
- The VaR models use a plain 250-day window with constant volatility and, for parametric and Monte Carlo, normal returns. Real returns have fatter tails.
- Experiment 2 prices the options with the fixed volatilities in `config/portfolio.json`, not with market quotes.
- Data: Kaggle S&P 500 daily closes (2013 to 2018), as in the rest of the project.
