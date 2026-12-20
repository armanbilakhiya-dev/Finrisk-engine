"""Thin HTTP layer for the FinRisk REST API. No Streamlit in here, so it is easy to test."""
import os

import requests

TIMEOUT = 3.0   # seconds; the dashboard must never hang on a dead API


class ApiError(Exception):
    """The API could not be reached, or it answered with a server error."""


def base_url():
    return os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


def default_portfolio():
    return os.getenv("PORTFOLIO_ID", "PTF-TECH-ALPHA")


def _request(method, path, **kwargs):
    try:
        return requests.request(method, base_url() + path, timeout=TIMEOUT, **kwargs)
    except requests.RequestException as exc:
        raise ApiError(f"Cannot reach the API at {base_url()} ({exc.__class__.__name__}).") from exc


def _check(response):
    if response.status_code >= 400:
        raise ApiError(f"The API answered {response.status_code} for {response.request.path_url}.")


def _error_text(response):
    """Turn a FastAPI error body into one readable line."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        parts = []
        for item in detail:
            field = ".".join(str(p) for p in item.get("loc", [])[1:])
            parts.append(f"{field}: {item.get('msg', 'invalid')}" if field else item.get("msg", "invalid"))
        return "; ".join(parts)
    return f"HTTP {response.status_code}"


def get_metrics(portfolio_id):
    """Latest metrics dict, or None while the first tick has not been processed (404)."""
    response = _request("GET", f"/portfolios/{portfolio_id}/metrics")
    if response.status_code == 404:
        return None
    _check(response)
    return response.json()


def get_history(portfolio_id, limit=200):
    response = _request("GET", f"/portfolios/{portfolio_id}/history", params={"limit": limit})
    _check(response)
    return response.json()


def get_alerts():
    response = _request("GET", "/alerts")
    _check(response)
    return response.json()


def post_rule(rule):
    """Returns (ok, message)."""
    response = _request("POST", "/rules", json=rule)
    if response.status_code == 200:
        return True, f"Rule {rule['rule_id']} saved."
    return False, _error_text(response)


def acknowledge(alert_id):
    """Returns (ok, message)."""
    response = _request("PATCH", f"/alerts/{alert_id}/acknowledge")
    if response.status_code == 200:
        return True, f"{alert_id} acknowledged."
    return False, _error_text(response)
