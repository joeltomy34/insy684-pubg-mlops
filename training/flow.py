"""Prefect training pipeline: data -> validation -> features -> experiments -> registry.

Every candidate is an MLflow run (params, per-epoch loss curves, validation + test metrics).
The best autoencoder is registered as `pubg-cheater-detector` and, if it passes the quality
gate, gets the `champion` alias that the API serves.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from prefect import flow, get_run_logger, task
from sklearn.ensemble import IsolationForest

from pubg import cheaters, data, features, synth
from pubg.config import (
    EXPERIMENT_NAME,
    FEATURES,
    MODEL_ALIAS,
    MODEL_NAME,
    MONITORED_FEATURES,
    RAW_COLS,
    REVIEW_BUDGET,
    SEED,
)
from pubg.model import AutoEncoder, CheaterDetector, CheaterDetectorPyfunc, train_autoencoder

SHARED_DIR = Path(os.getenv("SHARED_DIR", "shared"))

# Candidate configurations, taken from the notebook's experiment search (Section 7).
CANDIDATES = [
    {"name": "ae_v0_64-32-8_log", "hidden": [64, 32], "latent": 8, "lr": 1e-3, "prep": "log_standard"},
    {"name": "ae_128-64-32-4_log", "hidden": [128, 64, 32], "latent": 4, "lr": 1e-2, "prep": "log_standard"},
    {"name": "ae_128-64-32-8_std", "hidden": [128, 64, 32], "latent": 8, "lr": 1e-2, "prep": "standard"},
    {"name": "ae_128-64-32-4_std", "hidden": [128, 64, 32], "latent": 4, "lr": 1e-2, "prep": "standard"},
]


# ----------------------------------------------------------------------------- data tasks
@task
def load_data(data_path: str, n_sample: int, allow_synthetic: bool) -> tuple[pd.DataFrame, str]:
    log = get_run_logger()
    if os.path.exists(data_path):
        log.info(f"Loading Kaggle data from {data_path} (sample {n_sample:,})")
        return data.load_raw(data_path, n_sample=n_sample), "kaggle"
    if not allow_synthetic:
        raise FileNotFoundError(f"{data_path} not found and synthetic fallback disabled")
    log.warning(f"{data_path} not found -> using SYNTHETIC fallback data (demo/CI only)")
    return synth.generate_players(n_sample), "synthetic"


@task
def validate(df: pd.DataFrame) -> dict:
    data.validate_clean(df)
    return {"rows": len(df), "match_types": df["matchType"].value_counts().to_dict()}


@task
def load_production_data(max_rows: int, since: str | None = None) -> pd.DataFrame:
    """Recent production traffic (inputs only), minus confirmed cheaters.

    `since` (ISO timestamp, sent by the drift monitor) keeps only traffic from the drifted period.

    The autoencoder is unsupervised, so recent honest traffic is exactly what it needs to
    re-learn "normal" after a game patch.
    """
    from sqlalchemy import select

    from pubg.db import feedback, get_engine, predictions

    engine = get_engine()
    q = (
        select(predictions.c.inputs, feedback.c.is_cheater)
        .select_from(predictions.outerjoin(feedback, predictions.c.request_id == feedback.c.request_id))
        .order_by(predictions.c.id.desc())
        .limit(max_rows)
    )
    if since:
        q = q.where(predictions.c.created_at >= datetime.fromisoformat(since))
    with engine.connect() as conn:
        rows = conn.execute(q).fetchall()
    get_run_logger().info(f"loaded {len(rows)} production rows (since={since})")
    recs = [r.inputs if isinstance(r.inputs, dict) else json.loads(r.inputs) for r in rows if r.is_cheater != 1]
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    for c in RAW_COLS:
        if c not in df.columns:
            df[c] = 0.0
    df = df[RAW_COLS]
    df[[c for c in RAW_COLS if c != "matchType"]] = df[[c for c in RAW_COLS if c != "matchType"]].astype(float)
    return df


@task
def prepare(df: pd.DataFrame, source: str, prod: pd.DataFrame | None, prod_share: float) -> dict:
    df = df[RAW_COLS].copy()
    df["source"] = source
    tr, va, te = data.split(df)
    if prod is not None and len(prod):
        # Split recent traffic first (so validation/test rows are never duplicates of training rows),
        # then oversample its training part so it makes up `prod_share` of the training mix.
        prod = prod.copy()
        prod["source"] = "production"
        p_tr, p_va, p_te = data.split(prod)
        n_prod = int(len(tr) * prod_share / (1 - prod_share))
        p_tr = p_tr.sample(n=n_prod, replace=len(p_tr) < n_prod, random_state=SEED)
        tr = pd.concat([tr, p_tr], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
        va = pd.concat([va, p_va], ignore_index=True)
        te = pd.concat([te, p_te], ignore_index=True)
    return {
        "train": tr,
        "val": va,
        "test": te,
        "eval_val": cheaters.make_eval_set(va, seed=1),
        "eval_test": cheaters.make_eval_set(te, seed=2),
    }


# ----------------------------------------------------------------------------- model tasks
def _matrices(splits: dict, prep_mode: str):
    prep = features.Preprocessor(prep_mode, FEATURES).fit(features.build_features(splits["train"]))
    tf = lambda d: prep.transform(features.build_features(d))  # noqa: E731
    ev_va, ev_te = splits["eval_val"], splits["eval_test"]
    X_va_eval = tf(ev_va)
    return prep, tf(splits["train"]), X_va_eval[ev_va.is_cheater.values == 0], X_va_eval, tf(ev_te)


def _log_metrics(prefix: str, res: dict):
    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in res.items()})


@task
def train_baseline(splits: dict) -> dict:
    """Isolation Forest baseline plus the naive 'constant score' baseline."""
    with mlflow.start_run(run_name="baseline_isolation_forest", nested=True):
        prep, X_tr, _, X_va_eval, X_te_eval = _matrices(splits, "standard")
        mlflow.log_params(
            {
                "model_type": "IsolationForest",
                "n_estimators": 300,
                "max_samples": 4096,
                "prep": "standard",
                "n_features": X_tr.shape[1],
            }
        )
        f = IsolationForest(n_estimators=300, max_samples=min(4096, len(X_tr)), random_state=SEED, n_jobs=-1).fit(X_tr)
        val, _ = cheaters.evaluate(-f.score_samples(X_va_eval), splits["eval_val"])
        test, _ = cheaters.evaluate(-f.score_samples(X_te_eval), splits["eval_test"])
        _log_metrics("val", val)
        _log_metrics("test", test)
        naive_ap = float(splits["eval_test"].is_cheater.mean())  # AP of a random / constant score
        mlflow.log_metric("test_naive_avg_precision", naive_ap)
    return {"val": val, "test": test, "naive_ap": naive_ap}


@task
def train_candidate(cfg: dict, splits: dict, epochs: int) -> dict:
    with mlflow.start_run(run_name=cfg["name"], nested=True) as run:
        prep, X_tr, X_va_real, X_va_eval, X_te_eval = _matrices(splits, cfg["prep"])
        mlflow.log_params(
            {
                "model_type": "AutoEncoder",
                "hidden": cfg["hidden"],
                "latent": cfg["latent"],
                "lr": cfg["lr"],
                "prep": cfg["prep"],
                "batch_size": 1024,
                "max_epochs": epochs,
                "patience": 5,
                "n_features": X_tr.shape[1],
                "n_train": len(X_tr),
            }
        )

        def on_epoch(ep, tl, vl):
            mlflow.log_metrics({"train_mse": tl, "val_mse": vl}, step=ep)

        model, hist = train_autoencoder(
            AutoEncoder(X_tr.shape[1], tuple(cfg["hidden"]), cfg["latent"]),
            X_tr,
            X_va_real,
            lr=cfg["lr"],
            epochs=epochs,
            on_epoch=on_epoch,
        )
        val, _ = cheaters.evaluate(model.score(X_va_eval), splits["eval_val"])
        test, _ = cheaters.evaluate(model.score(X_te_eval), splits["eval_test"])
        _log_metrics("val", val)
        _log_metrics("test", test)
        mlflow.log_metrics({"epochs_run": hist["epochs_run"], "train_seconds": hist["seconds"]})
        # Calibrate the review threshold on "normal" players. After a game patch the new normal is
        # recent traffic, so use its held-out rows when there are enough of them.
        ev_va = splits["eval_val"]
        real = ev_va[ev_va.is_cheater == 0]
        prod_mask = (real["source"] == "production").values
        X_cal = X_va_real[prod_mask] if prod_mask.sum() >= 80 else X_va_real
        mlflow.log_metric("threshold_calibration_rows", len(X_cal))
        detector = CheaterDetector.from_validation(prep, model, X_cal, REVIEW_BUDGET)
        mlflow.log_metric("threshold", detector.threshold)
    return {"name": cfg["name"], "run_id": run.info.run_id, "val": val, "test": test, "detector": detector}


@task
def register_best(results: list[dict], baseline: dict, splits: dict, trigger: str) -> dict:
    log = get_run_logger()
    best = max(results, key=lambda r: r["val"]["avg_precision"])  # select on validation only
    test_ap = best["test"]["avg_precision"]
    gate = {
        "beats_naive": test_ap > 3 * baseline["naive_ap"],
        "close_to_or_beats_iforest": test_ap >= baseline["test"]["avg_precision"] - 0.05,
    }
    passed = all(gate.values())
    log.info(f"best={best['name']} test_AP={test_ap:.3f} IF={baseline['test']['avg_precision']:.3f} gate={gate}")

    example = splits["test"][RAW_COLS].head(5).copy()
    num = [c for c in RAW_COLS if c != "matchType"]
    example[num] = example[num].astype(float)  # all numeric inputs are doubles in the signature
    wrapper = CheaterDetectorPyfunc(best["detector"])
    with mlflow.start_run(run_id=best["run_id"], nested=True):
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=wrapper,
            input_example=example,
            signature=infer_signature(example, wrapper.predict(None, example)),
            registered_model_name=MODEL_NAME,
        )
        mlflow.set_tags({"selected": "true", "quality_gate": str(passed), "trigger": trigger})
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.set_model_version_tag(MODEL_NAME, version, "quality_gate", str(passed))
    client.set_model_version_tag(MODEL_NAME, version, "trigger", trigger)
    client.set_model_version_tag(MODEL_NAME, version, "test_avg_precision", f"{test_ap:.4f}")
    if passed:
        client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)
        log.info(f"Model version {version} promoted to @{MODEL_ALIAS}")
    else:
        log.warning(f"Model version {version} registered but NOT promoted (quality gate failed)")
    return {"version": version, "promoted": passed, "best": best["name"], "test": best["test"], "gate": gate}


@task
def publish_monitoring_assets(
    splits: dict, detector: CheaterDetector, used_production: bool, write_simulation_pool: bool
) -> dict:
    """Reference data for Evidently, and the unseen pool the traffic simulator replays."""
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    ev = splits["eval_val"]
    if used_production and (ev["source"] == "production").any():
        # After a game patch, recent traffic IS the new normal: use its held-out rows as reference.
        both = pd.concat([splits["eval_val"], splits["eval_test"]], ignore_index=True)
        ev = both[both["source"] == "production"]
    ev = ev.sample(n=min(5000, len(ev)), random_state=SEED)
    pred = detector.predict(ev[RAW_COLS])
    ref = (
        ev[MONITORED_FEATURES]
        .reset_index(drop=True)
        .assign(
            suspicion_score=pred["suspicion_score"].values,
            is_flagged=pred["is_flagged"].values,
            is_cheater=ev["is_cheater"].values,
        )
    )
    tmp = SHARED_DIR / "reference.csv.tmp"
    ref.to_csv(tmp, index=False)
    tmp.replace(SHARED_DIR / "reference.csv")
    out = {"reference_rows": len(ref)}

    pool_path = SHARED_DIR / "simulation_pool.csv"
    if write_simulation_pool or not pool_path.exists():
        te = splits["eval_test"]
        te = te[te["source"] != "production"]
        pool = te.sample(n=min(20000, len(te)), random_state=SEED)[RAW_COLS + ["is_cheater", "cheat_type"]]
        pool.to_csv(pool_path, index=False)
        out["simulation_pool_rows"] = len(pool)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "reference.csv"
        ref.to_csv(p, index=False)
        mlflow.log_artifact(str(p), artifact_path="monitoring")
    return out


# ----------------------------------------------------------------------------- the flow
@flow(name="pubg-training-flow", log_prints=True)
def training_flow(
    data_path: str = os.getenv("DATA_PATH", "data/raw/train_V2.csv"),
    n_sample: int = int(os.getenv("TRAIN_SAMPLE", "150000")),
    epochs: int = int(os.getenv("TRAIN_EPOCHS", "40")),
    quick: bool = os.getenv("TRAIN_QUICK", "false").lower() == "true",
    use_production_data: bool = False,
    production_rows: int = int(os.getenv("PRODUCTION_ROWS", "2000")),
    production_share: float = 0.3,
    production_since: str | None = None,
    trigger: str = "manual",
    allow_synthetic: bool = True,
) -> dict:
    mlflow.set_experiment(EXPERIMENT_NAME)
    df, source = load_data(data_path, n_sample, allow_synthetic)
    stats = validate(df)
    prod = load_production_data(production_rows, production_since) if use_production_data else None

    with mlflow.start_run(run_name=f"pipeline_{trigger}") as parent:
        mlflow.set_tags({"trigger": trigger, "data_source": source, "pipeline": "prefect"})
        mlflow.log_params(
            {
                "n_sample": n_sample,
                "data_source": source,
                "use_production_data": use_production_data,
                "production_rows_used": 0 if prod is None else len(prod),
                "quick": quick,
            }
        )
        mlflow.log_dict(stats, "data_stats.json")
        splits = prepare(df, source, prod, production_share)
        baseline = train_baseline(splits)
        cands = CANDIDATES[-2:] if quick else CANDIDATES
        results = [train_candidate(c, splits, epochs) for c in cands]
        reg = register_best(results, baseline, splits, trigger)
        best = next(r for r in results if r["name"] == reg["best"])
        assets = publish_monitoring_assets(
            splits, best["detector"], prod is not None and len(prod) > 0, write_simulation_pool=trigger != "drift"
        )
        mlflow.log_metrics({"registered_version": float(reg["version"]), "promoted": float(reg["promoted"])})
    summary = {"parent_run_id": parent.info.run_id, "data_source": source, **reg, **assets}
    summary.pop("test", None)
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    training_flow(trigger="cli")
