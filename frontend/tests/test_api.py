"""Exercise api.py against a tiny fake server, so the real HTTP code path runs."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import api

STATE = {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = self.path.split("?")[0]
        if route.endswith("/metrics"):
            if STATE.get("no_metrics"):
                return self._send(404, {"detail": "Metrics not found"})
            return self._send(200, {"live_pnl": 1.0, "positions": []})
        if route.endswith("/history"):
            return self._send(200, [{"live_pnl": 1.0}])
        if route == "/alerts":
            return self._send(STATE.get("alerts_status", 200), [{"alert_id": "ALT-R1", "state": "TRIGGERED"}])
        self._send(404, {"detail": "nope"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        if body.get("metric") == "bad":
            return self._send(422, {"detail": [{"loc": ["body", "metric"], "msg": "Input should be a valid option"}]})
        self._send(200, body)

    def do_PATCH(self):
        if "ALT-R1" in self.path:
            return self._send(200, {"alert_id": "ALT-R1", "state": "ACKNOWLEDGED"})
        self._send(404, {"detail": "Active alert not found"})


@pytest.fixture()
def server(monkeypatch):
    STATE.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("API_URL", f"http://127.0.0.1:{httpd.server_address[1]}/")
    yield
    httpd.shutdown()


def test_base_url_strips_trailing_slash(monkeypatch):
    monkeypatch.setenv("API_URL", "http://example.test:9000/")
    assert api.base_url() == "http://example.test:9000"


def test_get_metrics_returns_dict(server):
    assert api.get_metrics("P")["live_pnl"] == 1.0


def test_get_metrics_404_means_waiting(server):
    STATE["no_metrics"] = True
    assert api.get_metrics("P") is None


def test_history_and_alerts(server):
    assert api.get_history("P", limit=5) == [{"live_pnl": 1.0}]
    assert api.get_alerts()[0]["alert_id"] == "ALT-R1"


def test_server_error_raises_apierror(server):
    STATE["alerts_status"] = 500
    with pytest.raises(api.ApiError):
        api.get_alerts()


def test_unreachable_api_raises_apierror(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:1")      # nothing listens here
    with pytest.raises(api.ApiError, match="Cannot reach"):
        api.get_metrics("P")


def test_post_rule_ok_and_validation_error(server):
    ok, message = api.post_rule({"rule_id": "R1", "metric": "var_1d"})
    assert ok and "R1" in message
    ok, message = api.post_rule({"rule_id": "R2", "metric": "bad"})
    assert not ok and message == "metric: Input should be a valid option"


def test_acknowledge_ok_and_missing(server):
    assert api.acknowledge("ALT-R1")[0] is True
    ok, message = api.acknowledge("ALT-NOPE")
    assert not ok and "not found" in message
