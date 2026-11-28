"""Feature engineering and fit-on-train preprocessing (notebook Section 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, LOG_FEATS


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """Turn raw player-match stats into the model's feature table.

    Raw counts are normalised so they describe *how* someone played: kills per lobby size,
    headshot *rate*, kills per km walked, walking speed, etc.
    """
    f = pd.DataFrame(index=d.index)
    lobby = (100 - d["playersJoined"]) / 100 + 1  # > 1 for small lobbies
    kills = d["kills"].astype(float)
    has_kills = kills > 0
    safe_kills = kills.clip(lower=1)
    f["killsNorm"] = kills * lobby
    f["damageNorm"] = d["damageDealt"] * lobby
    f["headshotRate"] = np.where(has_kills, d["headshotKills"] / safe_kills, 0.0)
    f["killStreakRate"] = np.where(has_kills, d["killStreaks"] / safe_kills, 0.0)
    f["damagePerKill"] = np.where(has_kills, d["damageDealt"] / safe_kills, 0.0)
    total_dist = d["walkDistance"] + d["rideDistance"] + d["swimDistance"]
    f["killsPerKm"] = kills / (d["walkDistance"] / 1000 + 0.1)
    f["itemsPerKm"] = d["weaponsAcquired"] / (total_dist / 1000 + 0.1)
    f["walkSpeed"] = d["walkDistance"] / d["matchDuration"]
    f["killPlaceNorm"] = d["killPlace"] / d["playersJoined"]
    for c in [
        "longestKill",
        "DBNOs",
        "assists",
        "revives",
        "heals",
        "boosts",
        "weaponsAcquired",
        "walkDistance",
        "rideDistance",
        "swimDistance",
        "roadKills",
        "teamKills",
        "vehicleDestroys",
    ]:
        f[c] = d[c].astype(float)
    f["winPlacePerc"] = d["winPlacePerc"].astype(float)
    mt = d["matchType"].astype(str)
    f["isSolo"] = mt.str.startswith("solo").astype(float)
    f["isDuo"] = mt.str.startswith("duo").astype(float)
    f["isFPP"] = mt.str.endswith("fpp").astype(float)
    return f


class Preprocessor:
    """Select features, optionally log1p skewed ones, then standardise (fit on train only).

    mode: "standard" (the notebook's winner) or "log_standard".
    """

    def __init__(self, mode: str = "standard", features: list[str] | None = None):
        if mode not in ("standard", "log_standard"):
            raise ValueError(f"unknown preprocessing mode: {mode}")
        self.mode = mode
        self.features = list(FEATURES if features is None else features)
        self.log_feats = [c for c in LOG_FEATS if c in self.features]
        self.scaler: StandardScaler | None = None

    def _pre(self, F: pd.DataFrame) -> np.ndarray:
        F = F[self.features].copy()
        if self.mode == "log_standard":
            F[self.log_feats] = np.log1p(F[self.log_feats].clip(lower=0))
        return F.values.astype(np.float32)

    def fit(self, F: pd.DataFrame) -> Preprocessor:
        self.scaler = StandardScaler().fit(self._pre(F))
        return self

    def transform(self, F: pd.DataFrame) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("Preprocessor must be fitted before transform")
        X = self.scaler.transform(self._pre(F)).astype(np.float32)
        return np.clip(X, -50, 50)  # guard against blow-ups on extreme values

    def inverse(self, X: np.ndarray) -> pd.DataFrame:
        """Model outputs back to original feature units (used to explain flags)."""
        out = pd.DataFrame(self.scaler.inverse_transform(X), columns=self.features)
        if self.mode == "log_standard":
            out[self.log_feats] = np.expm1(out[self.log_feats])
        return out.clip(lower=0)
