"""Retraining trigger logic, kept pure so it can be unit-tested without a database."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass
class RetrainPolicy:
    drift_share_threshold: float = 0.5  # share of monitored columns that drifted
    flag_rate_threshold: float = 0.05  # model flags > 5x its 1% review budget
    consecutive_windows: int = 2  # require drift in N windows in a row (avoid one-off noise)
    cooldown: timedelta = timedelta(minutes=15)


def window_is_drifted(drift_share: float, flag_rate: float, policy: RetrainPolicy) -> bool:
    return drift_share >= policy.drift_share_threshold or flag_rate >= policy.flag_rate_threshold


def should_retrain(
    history: list[dict], last_retrain_at: datetime | None, now: datetime, policy: RetrainPolicy | None = None
) -> tuple[bool, str]:
    """history: most recent monitoring windows, newest last, each with drift_share and flag_rate."""
    policy = policy or RetrainPolicy()
    recent = history[-policy.consecutive_windows :]
    if len(recent) < policy.consecutive_windows:
        return False, "not enough monitoring windows yet"
    if not all(window_is_drifted(w["drift_share"], w["flag_rate"], policy) for w in recent):
        return False, "no sustained drift"
    if last_retrain_at is not None and now - last_retrain_at < policy.cooldown:
        return False, "drift sustained but retraining is in cooldown"
    last = recent[-1]
    return True, (
        f"drift sustained for {policy.consecutive_windows} windows "
        f"(drift_share={last['drift_share']:.2f}, flag_rate={last['flag_rate']:.3f})"
    )
