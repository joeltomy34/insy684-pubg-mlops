"""Container entrypoint: bootstrap a champion model if none exists, then serve the flow.

`flow.serve()` registers the deployment `pubg-training-flow/pubg-training` with the Prefect
server and waits for runs, triggered from the Prefect UI or by the drift monitor.
"""

import os
import time

import mlflow
import requests
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from pubg.config import MODEL_ALIAS, MODEL_NAME
from training.flow import training_flow


def wait_for(url: str, name: str, timeout: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=5).ok:
                print(f"{name} is up")
                return
        except requests.RequestException:
            pass
        print(f"waiting for {name} at {url} ...")
        time.sleep(5)
    raise TimeoutError(f"{name} not reachable at {url}")


def champion_exists() -> bool:
    try:
        MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        return True
    except MlflowException:
        return False


if __name__ == "__main__":
    wait_for(f"{mlflow.get_tracking_uri()}/health", "MLflow")
    wait_for(f"{os.environ['PREFECT_API_URL']}/health", "Prefect")
    if os.getenv("FORCE_TRAIN", "false").lower() == "true" or not champion_exists():
        print("No champion model yet -> running the training flow once")
        training_flow(trigger="bootstrap")
    training_flow.serve(name="pubg-training", tags=["pubg", "training"])
