"""Synthetic PUBG-like player-matches.

FALLBACK ONLY. Used by CI tests and by `docker compose up` when data/raw/train_V2.csv is
missing, so the stack always starts. Real results come from the Kaggle file.
The generator mimics the broad shape of the real data (skewed kills, distances tied to
survival time, squad-only DBNOs/revives) but not its exact distributions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SEED

_MATCH_TYPES = ["squad-fpp", "duo-fpp", "squad", "solo-fpp", "duo", "solo"]
_MATCH_P = [0.40, 0.23, 0.14, 0.12, 0.07, 0.04]


def generate_players(n: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mt = rng.choice(_MATCH_TYPES, size=n, p=_MATCH_P)
    solo = np.char.startswith(mt.astype(str), "solo")
    players = np.clip(np.round(rng.normal(94, 5, n)), 10, 100)
    duration = np.clip(rng.normal(1580, 260, n), 900, 2300).round()

    skill = rng.normal(0, 1, n)
    place = 1 / (1 + np.exp(-(0.9 * skill + rng.normal(0, 1, n))))
    win_place = np.clip(np.round(place, 4), 0, 1)
    survival = 0.08 + 0.92 * place**1.5  # share of the match survived

    walk = survival * rng.lognormal(np.log(2600), 0.45, n) * duration / 1600
    ride = np.where(rng.random(n) < 0.35, survival * rng.lognormal(np.log(1800), 0.9, n), 0.0)
    swim = np.where(rng.random(n) < 0.07, rng.exponential(30, n), 0.0)

    lam = np.exp(-0.9 + 0.7 * skill) * (0.4 + 1.2 * survival)
    kills = rng.poisson(lam)
    hs_p = rng.beta(2, 6, n)
    headshots = rng.binomial(kills, hs_p)
    streaks = np.where(kills > 0, np.minimum(kills, 1 + rng.binomial(np.maximum(kills - 1, 0), 0.25)), 0)
    damage = kills * rng.uniform(80, 120, n) + rng.gamma(1.5, 60, n) * survival
    longest = np.where(kills > 0, np.clip(rng.lognormal(np.log(25), 1.0, n), 1, 1000), 0.0)
    dbnos = np.where(solo, 0, rng.poisson(0.8 * kills + 0.2))
    assists = rng.poisson(0.25 * (1 + np.clip(skill, 0, None)))
    revives = np.where(solo, 0, rng.poisson(0.25 * survival))
    heals = rng.poisson(3.0 * survival**1.2)
    boosts = rng.poisson(2.5 * survival**1.3)
    weapons = rng.poisson(1 + 3.5 * survival)
    kill_place = np.clip(np.round(1 + (players - 1) * np.exp(-0.5 * kills) * rng.uniform(0.3, 1.0, n)), 1, players)

    return pd.DataFrame(
        {
            "assists": assists,
            "boosts": boosts,
            "damageDealt": damage.round(2),
            "DBNOs": dbnos,
            "headshotKills": headshots,
            "heals": heals,
            "killPlace": kill_place,
            "kills": kills,
            "killStreaks": streaks,
            "longestKill": longest.round(2),
            "matchDuration": duration,
            "revives": revives,
            "rideDistance": ride.round(1),
            "roadKills": (rng.random(n) < 0.003).astype(int),
            "swimDistance": swim.round(1),
            "teamKills": (rng.random(n) < 0.02).astype(int),
            "vehicleDestroys": (rng.random(n) < 0.007).astype(int),
            "walkDistance": walk.round(1),
            "weaponsAcquired": weapons,
            "winPlacePerc": win_place,
            "playersJoined": players,
            "matchType": mt.astype(str),
        }
    ).astype(
        {
            c: float
            for c in [
                "assists",
                "boosts",
                "DBNOs",
                "headshotKills",
                "heals",
                "killPlace",
                "kills",
                "killStreaks",
                "revives",
                "roadKills",
                "teamKills",
                "vehicleDestroys",
                "weaponsAcquired",
            ]
        }
    )
