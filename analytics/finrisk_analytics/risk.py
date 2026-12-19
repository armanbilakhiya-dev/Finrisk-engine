"""Volatility, correlation and 1-day Value-at-Risk.

Conventions, so nothing is a surprise later:
  - returns are daily LOG returns: ln(price_today / price_yesterday)
  - volatility is annualised with 252 trading days
  - VaR is returned as a NEGATIVE dollar number (a loss), like var_1d in the
    metrics schema. "-16,449" means: with 95% confidence we do not expect to
    lose more than $16,449 in one day.
  - exposures are dollar values: quantity x price for stock, and
    delta x quantity x multiplier x spot for options (delta-equivalent).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


def log_returns(prices):
    """Daily log returns from a price series or DataFrame (first row is dropped)."""
    p = pd.DataFrame(prices) if not isinstance(prices, (pd.Series, pd.DataFrame)) else prices
    return np.log(p / p.shift(1)).dropna()


def annualized_vol(returns, periods=TRADING_DAYS):
    """Sample standard deviation of daily returns, scaled to a year."""
    return float(np.std(np.asarray(returns), ddof=1) * np.sqrt(periods))


def rolling_vol(returns, window, periods=TRADING_DAYS):
    """Annualised volatility over a sliding window. Needs a pandas Series."""
    return returns.rolling(window).std(ddof=1) * np.sqrt(periods)


def correlation_matrix(returns_df):
    """Correlation between the columns of a returns DataFrame."""
    return returns_df.corr()


def parametric_var(exposures, cov_daily, confidence=0.95, horizon_days=1):
    """Variance-covariance (normal) VaR for a portfolio.

    exposures : dollar exposure per asset (1-D, same order as cov_daily)
    cov_daily : daily covariance matrix of returns (2-D)
    """
    w = np.asarray(exposures, dtype=float)
    cov = np.atleast_2d(np.asarray(cov_daily, dtype=float))
    portfolio_sigma = np.sqrt(w @ cov @ w)
    z = norm.ppf(confidence)
    return float(-z * portfolio_sigma * np.sqrt(horizon_days))


def portfolio_pnl(returns_df, exposures):
    """Replay historical days on today's exposures: one P&L number per day."""
    simple = np.expm1(returns_df.to_numpy())      # log return -> simple return
    return simple @ np.asarray(exposures, dtype=float)


def historical_var(pnl, confidence=0.95):
    """Historical-simulation VaR: the (1 - confidence) percentile of daily P&L."""
    return float(np.percentile(np.asarray(pnl), (1.0 - confidence) * 100.0))
