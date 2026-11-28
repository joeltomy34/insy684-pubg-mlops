"""Monitoring database schema (PostgreSQL in the stack, SQLite also works for tests)."""

from __future__ import annotations

import os

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, Integer, MetaData, String, Table, create_engine, func

metadata = MetaData()

predictions = Table(
    "predictions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String(36), unique=True, index=True, nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), index=True),
    Column("model_version", String(32)),
    Column("inputs", JSON, nullable=False),
    Column("suspicion_score", Float, nullable=False),
    Column("threshold", Float, nullable=False),
    Column("is_flagged", Integer, nullable=False),
    Column("latency_ms", Float),
)

# Ground truth arrives later (in the simulator: right after the prediction).
feedback = Table(
    "feedback",
    metadata,
    Column("request_id", String(36), primary_key=True),
    Column("is_cheater", Integer, nullable=False),
    Column("cheat_type", String(32)),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

# One row per Evidently run (Grafana reads this).
monitoring_metrics = Table(
    "monitoring_metrics",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), index=True),
    Column("model_version", String(32)),
    Column("n_rows", Integer),
    Column("n_labelled", Integer),
    Column("dataset_drift", Boolean),
    Column("drift_share", Float),
    Column("n_drifted_columns", Integer),
    Column("score_drift_pvalue", Float),
    Column("flag_rate", Float),
    Column("mean_score", Float),
    Column("precision", Float),
    Column("recall", Float),
    Column("f1", Float),
    Column("accuracy", Float),
)

feature_drift = Table(
    "feature_drift",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), index=True),
    Column("feature", String(64)),
    Column("drift_score", Float),
    Column("drifted", Boolean),
)

retraining_events = Table(
    "retraining_events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), index=True),
    Column("reason", String(255)),
    Column("drift_share", Float),
    Column("flow_run_id", String(64)),
    Column("status", String(32)),
)


def get_engine(url: str | None = None):
    url = url or os.getenv("MONITORING_DB_URL", "sqlite:///monitoring.db")
    return create_engine(url, pool_pre_ping=True, future=True)


def init_db(engine) -> None:
    metadata.create_all(engine)
