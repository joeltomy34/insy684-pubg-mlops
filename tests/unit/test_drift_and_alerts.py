"""Drift detection: injected drift is flagged by Evidently and triggers retraining."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from monitoring.monitor import compute_metrics
from pubg.alerts import RetrainPolicy, should_retrain
from pubg.config import MONITORED_FEATURES
from pubg.drift import apply_patch_drift


def _monitor_frame(detector, raw: pd.DataFrame, labels) -> pd.DataFrame:
    pred = detector.predict(raw)
    return (
        raw[MONITORED_FEATURES]
        .reset_index(drop=True)
        .assign(
            suspicion_score=pred["suspicion_score"].values,
            is_flagged=pred["is_flagged"].values,
            is_cheater=list(labels),
        )
    )


@pytest.fixture(scope="module")
def reference(detector, splits):
    ev = splits["eval_val"].sample(3000, random_state=0)
    return _monitor_frame(detector, ev, ev["is_cheater"])


def test_drift_function_is_identity_at_zero_intensity(players):
    pd.testing.assert_frame_equal(apply_patch_drift(players.head(50), 0.0, seed=1), players.head(50))


def test_no_drift_on_fresh_data_from_same_distribution(detector, splits, reference):
    cur = splits["eval_test"].sample(500, random_state=1)
    metrics, _ = compute_metrics(reference, _monitor_frame(detector, cur, cur["is_cheater"]))
    assert not metrics["dataset_drift"]
    assert metrics["flag_rate"] < 0.05


def test_injected_drift_is_detected_and_triggers_retraining(detector, splits, reference):
    cur = splits["eval_test"].sample(500, random_state=2)
    drifted = apply_patch_drift(cur, 1.0, seed=3)
    metrics, per_feature = compute_metrics(reference, _monitor_frame(detector, drifted, cur["is_cheater"]))
    assert metrics["dataset_drift"]
    assert metrics["drift_share"] >= 0.5
    assert {"walkDistance", "weaponsAcquired"} <= {f["feature"] for f in per_feature if f["drifted"]}
    assert metrics["flag_rate"] > 0.05  # the old model now flags honest players

    window = {"drift_share": metrics["drift_share"], "flag_rate": metrics["flag_rate"]}
    go, reason = should_retrain([window, window], last_retrain_at=None, now=datetime.now(UTC))
    assert go and "drift sustained" in reason


def test_single_drifted_window_does_not_trigger():
    w = {"drift_share": 0.9, "flag_rate": 0.2}
    ok = {"drift_share": 0.0, "flag_rate": 0.01}
    assert not should_retrain([w], None, datetime.now(UTC))[0]
    assert not should_retrain([w, ok], None, datetime.now(UTC))[0]


def test_cooldown_blocks_back_to_back_retraining():
    w = {"drift_share": 0.9, "flag_rate": 0.2}
    now = datetime.now(UTC)
    policy = RetrainPolicy(cooldown=timedelta(minutes=10))
    assert not should_retrain([w, w], now - timedelta(minutes=3), now, policy)[0]
    assert should_retrain([w, w], now - timedelta(minutes=11), now, policy)[0]


def test_high_flag_rate_alone_counts_as_drift():
    w = {"drift_share": 0.1, "flag_rate": 0.12}
    assert should_retrain([w, w], None, datetime.now(UTC))[0]
