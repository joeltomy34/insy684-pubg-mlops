"""Synthetic cheater injection and evaluation (notebook Sections 4-5).

The Kaggle data has no cheater labels, so evaluation sets are built by copying real
player-matches and altering them into three cheat archetypes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import ARCHETYPES, REVIEW_BUDGET


def inject_cheaters(base: pd.DataFrame, n_per_type: int, seed: int) -> pd.DataFrame:
    """Copy random real rows from `base` and alter them into synthetic cheaters."""
    rng = np.random.default_rng(seed)
    out = []
    for kind in ARCHETYPES:
        c = base.sample(n=n_per_type, random_state=int(rng.integers(1e9)), replace=n_per_type > len(base))
        c = c.copy().reset_index(drop=True)
        n = len(c)

        def U(a, b, n=n):
            return rng.uniform(a, b, n)

        solo = c["matchType"].astype(str).str.startswith("solo").values
        if kind == "aimbot":
            add = rng.integers(10, 31, n)
            c["kills"] = c["kills"] + add
            c["headshotKills"] = np.round(c["kills"] * U(0.60, 0.95))
            c["damageDealt"] = c["damageDealt"] + add * U(100, 140)
            c["longestKill"] = np.maximum(c["longestKill"], U(250, 700))
            c["killStreaks"] = np.minimum(c["kills"], rng.integers(3, 9, n))
            c["DBNOs"] = np.where(solo, 0, c["DBNOs"] + np.round(add * U(0.3, 0.6)))
            c["winPlacePerc"] = U(0.85, 1.0)
            c["killPlace"] = rng.integers(1, 4, n)
        elif kind == "esp":
            add = rng.integers(3, 9, n)
            c["kills"] = c["kills"] + add
            c["headshotKills"] = np.round(c["kills"] * U(0.35, 0.55))
            c["damageDealt"] = c["damageDealt"] + add * U(90, 120)
            c["longestKill"] = np.maximum(c["longestKill"], U(80, 250))
            c["killStreaks"] = np.minimum(c["kills"], np.maximum(c["killStreaks"], rng.integers(1, 4, n)))
            c["walkDistance"] = c["walkDistance"] * U(0.4, 0.8)
            c["winPlacePerc"] = U(0.7, 1.0)
            c["killPlace"] = rng.integers(1, 11, n)
        else:  # speed_loot
            add = rng.integers(2, 7, n)
            c["walkDistance"] = U(11_000, 25_000)
            c["weaponsAcquired"] = c["weaponsAcquired"] + rng.integers(12, 31, n)
            c["kills"] = c["kills"] + add
            c["headshotKills"] = c["headshotKills"] + np.round(add * U(0.2, 0.4))
            c["damageDealt"] = c["damageDealt"] + add * U(80, 110)
            c["killStreaks"] = np.minimum(c["kills"], np.maximum(c["killStreaks"], 1))
            c["winPlacePerc"] = np.maximum(c["winPlacePerc"], U(0.5, 1.0))
            c["killPlace"] = np.minimum(c["killPlace"], rng.integers(1, 15, n))
        c["cheat_type"] = kind
        out.append(c)
    return pd.concat(out, ignore_index=True)


def make_eval_set(base: pd.DataFrame, seed: int, frac: float = 0.01) -> pd.DataFrame:
    """Real rows (label 0) plus ~`frac` injected cheaters (label 1)."""
    n_per = max(1, int(len(base) * frac / len(ARCHETYPES)))
    real = base.copy()
    real["cheat_type"] = "real"
    ev = pd.concat([real, inject_cheaters(base, n_per, seed)], ignore_index=True)
    ev["is_cheater"] = (ev["cheat_type"] != "real").astype(int)
    return ev


def threshold_for_budget(real_scores: np.ndarray, budget: float = REVIEW_BUDGET) -> float:
    """Score above which the top `budget` share of *real* players is flagged (label-free choice)."""
    return float(np.quantile(real_scores, 1 - budget))


def evaluate(scores: np.ndarray, ev: pd.DataFrame, budget: float = REVIEW_BUDGET) -> tuple[dict, float]:
    """ROC-AUC, average precision, and recall/precision at the review budget, per archetype too."""
    y = ev["is_cheater"].values
    thr = threshold_for_budget(scores[y == 0], budget)
    flagged = scores > thr
    res = {
        "roc_auc": float(roc_auc_score(y, scores)),
        "avg_precision": float(average_precision_score(y, scores)),
        "recall_at_budget": float(flagged[y == 1].mean()),
        "precision_at_budget": float(y[flagged].mean()) if flagged.any() else 0.0,
    }
    for k in ARCHETYPES:
        mask = ev["cheat_type"].values == k
        res[f"recall_{k}"] = float(flagged[mask].mean()) if mask.any() else 0.0
    return res, thr
