"""Drift & performance monitor (Evidently).

Every MONITOR_INTERVAL seconds:
  1. read the latest WINDOW_SIZE logged predictions of the current model (+ ground truth),
  2. compare them with the reference data written by the training flow (Evidently),
  3. store drift + quality metrics in PostgreSQL (Grafana reads them),
  4. if drift is sustained, trigger the Prefect retraining deployment.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from evidently import ColumnMapping
from evidently.metrics import ClassificationQualityMetric, DataDriftTable, DatasetDriftMetric
from evidently.report import Report
from sqlalchemy import func, select

from pubg.alerts import RetrainPolicy, should_retrain
from pubg.config import MONITORED_FEATURES
from pubg.db import feature_drift, feedback, get_engine, init_db, monitoring_metrics, predictions, retraining_events

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s monitor %(message)s")
log = logging.getLogger("monitor")

DRIFT_COLUMNS = MONITORED_FEATURES + ["suspicion_score"]
REFERENCE = Path(os.getenv("REFERENCE_PATH", "/shared/reference.csv"))
INTERVAL = int(os.getenv("MONITOR_INTERVAL", "60"))
WINDOW = int(os.getenv("WINDOW_SIZE", "500"))
MIN_ROWS = int(os.getenv("MIN_ROWS", "200"))
PREFECT_API = os.getenv("PREFECT_API_URL", "http://prefect:4200/api")
DEPLOYMENT = os.getenv("RETRAIN_DEPLOYMENT", "pubg-training-flow/pubg-training")
PRODUCTION_ROWS = int(os.getenv("PRODUCTION_ROWS", "2000"))  # most recent rows used for retraining
AUTO_RETRAIN = os.getenv("AUTO_RETRAIN", "true").lower() == "true"
POLICY = RetrainPolicy(
    drift_share_threshold=float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.5")),
    flag_rate_threshold=float(os.getenv("FLAG_RATE_THRESHOLD", "0.05")),
    consecutive_windows=int(os.getenv("CONSECUTIVE_WINDOWS", "2")),
    cooldown=timedelta(minutes=int(os.getenv("RETRAIN_COOLDOWN_MINUTES", "15"))),
)


def load_window(engine, window: int = WINDOW) -> pd.DataFrame:
    """Latest predictions made by the most recent model version, joined with ground truth."""
    with engine.connect() as conn:
        latest = conn.execute(select(predictions.c.model_version).order_by(predictions.c.id.desc()).limit(1)).scalar()
        if latest is None:
            return pd.DataFrame()
        q = (
            select(
                predictions.c.inputs,
                predictions.c.suspicion_score,
                predictions.c.is_flagged,
                predictions.c.model_version,
                predictions.c.created_at,
                feedback.c.is_cheater,
            )
            .select_from(predictions.outerjoin(feedback, predictions.c.request_id == feedback.c.request_id))
            .where(predictions.c.model_version == latest)
            .order_by(predictions.c.id.desc())
            .limit(window)
        )
        rows = conn.execute(q).fetchall()
    recs = []
    for r in rows:
        inputs = r.inputs if isinstance(r.inputs, dict) else json.loads(r.inputs)
        recs.append(
            {
                **{c: inputs.get(c) for c in MONITORED_FEATURES},
                "suspicion_score": r.suspicion_score,
                "is_flagged": r.is_flagged,
                "is_cheater": r.is_cheater,
                "model_version": r.model_version,
                "created_at": r.created_at,
            }
        )
    return pd.DataFrame(recs)


def compute_metrics(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Run Evidently: data drift on inputs + score, classification quality where labels exist."""
    drift_map = ColumnMapping(numerical_features=DRIFT_COLUMNS, target=None, prediction=None)
    drift = Report(metrics=[DatasetDriftMetric(columns=DRIFT_COLUMNS), DataDriftTable(columns=DRIFT_COLUMNS)])
    drift.run(
        reference_data=reference[DRIFT_COLUMNS],
        current_data=current[DRIFT_COLUMNS].astype(float),
        column_mapping=drift_map,
    )
    res = drift.as_dict()["metrics"]
    ds, table = res[0]["result"], res[1]["result"]["drift_by_columns"]
    per_feature = [
        {"feature": k, "drift_score": float(v["drift_score"]), "drifted": bool(v["drift_detected"])}
        for k, v in table.items()
    ]
    metrics = {
        "n_rows": len(current),
        "dataset_drift": bool(ds["dataset_drift"]),
        "drift_share": float(ds["share_of_drifted_columns"]),
        "n_drifted_columns": int(ds["number_of_drifted_columns"]),
        "score_drift_pvalue": float(table["suspicion_score"]["drift_score"]),
        "flag_rate": float(current["is_flagged"].mean()),
        "mean_score": float(current["suspicion_score"].mean()),
        "n_labelled": 0,
        "precision": None,
        "recall": None,
        "f1": None,
        "accuracy": None,
    }
    labelled = current.dropna(subset=["is_cheater"])
    if len(labelled) >= 50:
        cls_map = ColumnMapping(
            target="is_cheater",
            prediction="is_flagged",
            task="classification",
            numerical_features=[],
            categorical_features=[],
        )
        cols = ["is_cheater", "is_flagged"]
        cls = Report(metrics=[ClassificationQualityMetric()])
        cls.run(
            reference_data=reference[cols].astype(int), current_data=labelled[cols].astype(int), column_mapping=cls_map
        )
        q = cls.as_dict()["metrics"][0]["result"]["current"]
        metrics.update(
            n_labelled=len(labelled), precision=q["precision"], recall=q["recall"], f1=q["f1"], accuracy=q["accuracy"]
        )
    return metrics, per_feature


def trigger_retraining(reason: str, since: datetime | None = None) -> str:
    """Start the Prefect deployment. `since` = start of the drifted period: retrain on traffic after it."""
    flow_name, dep_name = DEPLOYMENT.split("/")
    dep = requests.get(f"{PREFECT_API}/deployments/name/{flow_name}/{dep_name}", timeout=10)
    dep.raise_for_status()
    run = requests.post(
        f"{PREFECT_API}/deployments/{dep.json()['id']}/create_flow_run",
        timeout=10,
        json={
            "parameters": {
                "trigger": "drift",
                "use_production_data": True,
                "production_rows": PRODUCTION_ROWS,
                "production_since": since.isoformat() if since else None,
            },
            "tags": ["auto-retrain", "drift"],
            "name": f"drift-retrain-{datetime.now(UTC):%Y%m%d-%H%M%S}",
        },
    )
    run.raise_for_status()
    return run.json()["id"]


def last_retrain_time(engine) -> datetime | None:
    with engine.connect() as conn:
        ts = conn.execute(
            select(func.max(retraining_events.c.created_at)).where(retraining_events.c.status == "triggered")
        ).scalar()
    if ts is not None and ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts


_last_seen = {"id": None}


def run_once(engine, reference: pd.DataFrame, history: list[dict]) -> dict | None:
    with engine.connect() as conn:
        newest = conn.execute(select(func.max(predictions.c.id))).scalar()
    if newest is not None and newest == _last_seen["id"]:
        log.info("no new predictions since the last run, skipping")  # don't count a stale window twice
        return None
    current = load_window(engine)
    if len(current) < MIN_ROWS:
        log.info("only %d rows for the current model, waiting for %d", len(current), MIN_ROWS)
        return None
    _last_seen["id"] = newest
    metrics, per_feature = compute_metrics(reference, current)
    metrics["model_version"] = str(current["model_version"].iloc[0])
    with engine.begin() as conn:
        conn.execute(monitoring_metrics.insert().values(**metrics))
        conn.execute(feature_drift.insert(), per_feature)
    log.info(
        "v%s rows=%d drift_share=%.2f flag_rate=%.3f precision=%s",
        metrics["model_version"],
        metrics["n_rows"],
        metrics["drift_share"],
        metrics["flag_rate"],
        metrics["precision"],
    )

    history.append({**metrics, "at": datetime.now(UTC), "window_start": pd.to_datetime(current["created_at"]).min()})
    del history[:-10]
    go, why = should_retrain(history, last_retrain_time(engine), datetime.now(UTC), POLICY)
    if go and AUTO_RETRAIN:
        try:
            # retrain on traffic from the start of the latest window (fully inside the drifted period)
            since = history[-1]["window_start"].to_pydatetime()
            run_id, status = trigger_retraining(why, since), "triggered"
        except Exception as e:
            run_id, status = None, f"failed: {e.__class__.__name__}"
        with engine.begin() as conn:
            conn.execute(
                retraining_events.insert().values(
                    reason=why, drift_share=metrics["drift_share"], flow_run_id=run_id, status=status[:32]
                )
            )
        log.warning("RETRAINING %s (%s) flow_run=%s", status, why, run_id)
        history.clear()
    return metrics


def main():
    engine = get_engine()
    for _ in range(60):
        try:
            init_db(engine)
            break
        except Exception:
            log.info("waiting for database ...")
            time.sleep(5)
    history: list[dict] = []
    ref_mtime, reference = None, None
    while True:
        try:
            if REFERENCE.exists() and REFERENCE.stat().st_mtime != ref_mtime:
                ref_mtime, reference = REFERENCE.stat().st_mtime, pd.read_csv(REFERENCE)
                history.clear()
                log.info("loaded reference data (%d rows)", len(reference))
            if reference is None:
                log.info("no reference data yet (first training run in progress)")
            else:
                run_once(engine, reference, history)
        except Exception:
            log.exception("monitoring cycle failed")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
