"""Loads the champion model from the MLflow registry and hot-swaps it after retraining."""

from __future__ import annotations

import logging
import os
import threading
import time

import mlflow.pyfunc
from mlflow.tracking import MlflowClient

from pubg.config import MODEL_ALIAS, MODEL_NAME

log = logging.getLogger("model_store")


class ModelStore:
    def __init__(self, model_uri: str | None = None, refresh_seconds: int = 30):
        # MODEL_URI can point at a local folder (integration test) instead of the registry.
        self.model_uri = model_uri or os.getenv("MODEL_URI") or f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        self.from_registry = self.model_uri.startswith("models:/")
        self.refresh_seconds = refresh_seconds
        self.model = None
        self.version: str | None = None
        self.last_error: str | None = None
        self._lock = threading.Lock()

    def _registry_version(self) -> str | None:
        if not self.from_registry:
            return "local"
        return str(MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version)

    def refresh(self) -> bool:
        """Load the model if the champion version changed. Returns True if a new model was loaded."""
        try:
            version = self._registry_version()
            if version == self.version and self.model is not None:
                return False
            uri = f"models:/{MODEL_NAME}/{version}" if self.from_registry else self.model_uri
            model = mlflow.pyfunc.load_model(uri)
            with self._lock:
                self.model, self.version, self.last_error = model, version, None
            log.info("loaded model version %s", version)
            return True
        except Exception as e:  # registry empty while the first training run is still going
            self.last_error = str(e)
            log.warning("model not available yet: %s", e)
            return False

    def start_background_refresh(self) -> None:
        def loop():
            while True:
                self.refresh()
                time.sleep(self.refresh_seconds)

        threading.Thread(target=loop, daemon=True, name="model-refresh").start()

    def predict(self, df):
        with self._lock:
            model, version = self.model, self.version
        if model is None:
            raise RuntimeError("model not loaded")
        return model.predict(df), version
