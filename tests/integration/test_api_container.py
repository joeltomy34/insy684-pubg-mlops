"""Integration: start the API *container* with a freshly trained model and send it requests.

Run with:  pytest -m integration
Needs Docker and the API image (CI builds it first):  docker build -f api/Dockerfile -t pubg-mlops-api:test .
"""

import os
import shutil
import subprocess
import time
import uuid

import mlflow.pyfunc
import pytest
import requests

from pubg.model import CheaterDetectorPyfunc
from tests.conftest import AIMBOT, TYPICAL, as_frame

IMAGE = os.getenv("API_IMAGE", "pubg-mlops-api:test")
PORT = int(os.getenv("API_TEST_PORT", "18000"))

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def api_container(detector, tmp_path_factory):
    if shutil.which("docker") is None:
        pytest.skip("docker not available")
    model_dir = tmp_path_factory.mktemp("model") / "pyfunc"
    example = as_frame(TYPICAL)
    mlflow.pyfunc.save_model(str(model_dir), python_model=CheaterDetectorPyfunc(detector), input_example=example)
    os.chmod(model_dir, 0o755)
    name = f"pubg-api-it-{uuid.uuid4().hex[:8]}"
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"{PORT}:8000",
            "-v",
            f"{model_dir}:/model:ro",
            "-e",
            "MODEL_URI=/model",
            IMAGE,
        ],
        check=True,
    )
    base = f"http://localhost:{PORT}"
    try:
        for _ in range(60):
            try:
                if requests.get(f"{base}/health", timeout=2).json().get("model_loaded"):
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True).stdout
            pytest.fail(f"API container did not become healthy:\n{logs[-3000:]}")
        yield base
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


def test_container_serves_predictions(api_container):
    r = requests.post(f"{api_container}/predict", json=TYPICAL, timeout=10)
    assert r.status_code == 200
    assert r.json()["is_flagged"] is False
    assert requests.post(f"{api_container}/predict", json=AIMBOT, timeout=10).json()["is_flagged"] is True


def test_container_rejects_bad_input(api_container):
    r = requests.post(f"{api_container}/predict", json={**TYPICAL, "headshotKills": 50}, timeout=10)
    assert r.status_code == 422


def test_container_exposes_metrics(api_container):
    assert "pubg_api_requests_total" in requests.get(f"{api_container}/metrics", timeout=10).text
