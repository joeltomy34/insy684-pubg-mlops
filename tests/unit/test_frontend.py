"""Frontend: renders, shows API results and readable errors."""

import requests

from frontend import app as fe


def _form():
    return {name: str(default) for name, _, _, default, _ in fe.FIELDS}


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def test_form_renders():
    r = fe.app.test_client().get("/?preset=aimbot")
    assert r.status_code == 200 and b"Check player" in r.data


def test_non_numeric_input_is_caught_before_calling_api(monkeypatch):
    monkeypatch.setattr(fe.requests, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    r = fe.app.test_client().post("/", data={**_form(), "kills": "lots"})
    assert b"must be a whole number" in r.data


def test_result_is_shown(monkeypatch):
    body = {
        "verdict": "Likely cheater - send for review",
        "is_flagged": True,
        "suspicion_score": 9.1,
        "threshold": 1.2,
        "percentile": 99.9,
        "model_version": "3",
        "request_id": "x",
        "latency_ms": 3,
        "reasons": [
            {"label": "Headshot rate", "feature": "headshotRate", "actual": 0.9, "expected": 0.2, "share_of_error": 0.5}
        ],
    }
    monkeypatch.setattr(fe.requests, "post", lambda *a, **k: _Resp(200, body))
    r = fe.app.test_client().post("/", data=_form())
    assert b"Likely cheater" in r.data and b"Headshot rate" in r.data


def test_api_down_shows_friendly_error(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError()

    monkeypatch.setattr(fe.requests, "post", boom)
    r = fe.app.test_client().post("/", data=_form())
    assert b"Could not reach the model API" in r.data
