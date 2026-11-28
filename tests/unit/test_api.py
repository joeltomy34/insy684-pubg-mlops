"""API contract: valid input gets a readable prediction, bad input is rejected cleanly."""

import pytest
from fastapi.testclient import TestClient

from tests.conftest import AIMBOT, TYPICAL


class _Pyfunc:
    def __init__(self, detector):
        self.detector = detector

    def predict(self, df):
        return self.detector.predict(df)


@pytest.fixture
def client(detector, monkeypatch, tmp_path):
    monkeypatch.setenv("MONITORING_DB_URL", f"sqlite:///{tmp_path}/mon.db")
    from api.app import main

    monkeypatch.setattr(main.store, "refresh", lambda: False)
    monkeypatch.setattr(main.store, "start_background_refresh", lambda: None)
    main.store.model, main.store.version = _Pyfunc(detector), "7"
    with TestClient(main.app) as c:
        yield c
    main.store.model = None


def test_valid_request_returns_readable_prediction(client):
    r = client.post("/predict", json={k: v for k, v in TYPICAL.items() if k not in ("roadKills", "teamKills")})
    assert r.status_code == 200
    body = r.json()
    assert body["is_flagged"] is False and body["verdict"].startswith("Looks like")
    assert body["model_version"] == "7" and len(body["reasons"]) == 3 and body["reasons"][0]["label"]


def test_aimbot_request_is_flagged(client):
    assert client.post("/predict", json=AIMBOT).json()["is_flagged"] is True


@pytest.mark.parametrize(
    "change, field",
    [
        ({"headshotKills": 9, "kills": 2}, "headshotKills"),
        ({"kills": -1}, "kills"),
        ({"matchType": "zombies"}, "matchType"),
        ({"winPlacePerc": 1.5}, "winPlacePerc"),
    ],
)
def test_bad_input_returns_422_with_message(client, change, field):
    r = client.post("/predict", json={**TYPICAL, **change})
    assert r.status_code == 422
    assert any(field in (e["field"] + e["message"]) for e in r.json()["errors"])


def test_missing_field_returns_422(client):
    payload = dict(TYPICAL)
    payload.pop("walkDistance")
    assert client.post("/predict", json=payload).status_code == 422


def test_503_when_model_not_loaded(client):
    from api.app import main

    main.store.model = None
    assert client.post("/predict", json=TYPICAL).status_code == 503
    assert client.get("/health").json()["model_loaded"] is False


def test_prediction_is_logged_and_feedback_accepted(client):
    rid = client.post("/predict", json=TYPICAL).json()["request_id"]
    assert client.post("/feedback", json={"request_id": rid, "is_cheater": False}).status_code == 202


def test_metrics_endpoint_exposes_prometheus_counters(client):
    client.post("/predict", json=TYPICAL)
    text = client.get("/metrics").text
    assert "pubg_api_requests_total" in text and "pubg_api_request_latency_seconds_bucket" in text
    assert "pubg_predictions_total" in text
