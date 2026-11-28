"""Drift injection used by the traffic simulator and the tests.

Scenario: a *game patch* (bigger map, faster vehicles, more loot, shorter matches) changes
what normal play looks like. Honest players now move further and loot more, which the old
autoencoder has never seen, so it starts flagging them. That is the drift we want the
monitoring stack to catch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_patch_drift(df: pd.DataFrame, intensity: float = 1.0, seed: int | None = None) -> pd.DataFrame:
    """Return a drifted copy. intensity=0 leaves data unchanged, 1 is the full patch effect."""
    if not 0 <= intensity <= 2:
        raise ValueError("intensity must be between 0 and 2")
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    k = intensity
    out["walkDistance"] = out["walkDistance"] * (1 + 0.9 * k * rng.uniform(0.7, 1.3, n))
    out["rideDistance"] = out["rideDistance"] * (1 + 1.5 * k) + k * rng.exponential(900, n)
    out["weaponsAcquired"] = out["weaponsAcquired"] + np.round(k * rng.poisson(4, n))
    out["heals"] = out["heals"] + np.round(k * rng.poisson(2, n))
    out["boosts"] = out["boosts"] + np.round(k * rng.poisson(2, n))
    out["longestKill"] = out["longestKill"] * (1 + 0.6 * k)
    out["matchDuration"] = (out["matchDuration"] * (1 - 0.25 * k)).clip(lower=300).round()
    return out
