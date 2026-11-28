"""Shared fixtures: a small synthetic dataset and a quickly trained detector (session-scoped)."""

import pandas as pd
import pytest

from pubg import cheaters, data, features, synth
from pubg.config import FEATURES, RAW_COLS

TYPICAL = {
    "matchType": "squad-fpp",
    "playersJoined": 96,
    "matchDuration": 1800,
    "kills": 2,
    "headshotKills": 0,
    "killStreaks": 1,
    "killPlace": 30,
    "damageDealt": 175.5,
    "longestKill": 45.2,
    "DBNOs": 1,
    "assists": 0,
    "revives": 1,
    "heals": 2,
    "boosts": 3,
    "weaponsAcquired": 5,
    "walkDistance": 2400,
    "rideDistance": 0,
    "swimDistance": 0,
    "winPlacePerc": 0.72,
    "roadKills": 0,
    "teamKills": 0,
    "vehicleDestroys": 0,
}
AIMBOT = {
    **TYPICAL,
    "kills": 24,
    "headshotKills": 20,
    "killStreaks": 7,
    "killPlace": 1,
    "damageDealt": 2900,
    "longestKill": 540,
    "DBNOs": 9,
    "winPlacePerc": 1.0,
}


def as_frame(*rows: dict) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))[RAW_COLS]
    num = [c for c in RAW_COLS if c != "matchType"]
    df[num] = df[num].astype(float)
    return df


@pytest.fixture(scope="session")
def players() -> pd.DataFrame:
    return synth.generate_players(20_000, seed=0)


@pytest.fixture(scope="session")
def splits(players):
    tr, va, te = data.split(players)
    return {
        "train": tr,
        "val": va,
        "test": te,
        "eval_val": cheaters.make_eval_set(va, seed=1),
        "eval_test": cheaters.make_eval_set(te, seed=2),
    }


@pytest.fixture(scope="session")
def detector(splits):
    from pubg.model import AutoEncoder, CheaterDetector, train_autoencoder

    prep = features.Preprocessor("standard", FEATURES).fit(features.build_features(splits["train"]))
    X = lambda d: prep.transform(features.build_features(d))  # noqa: E731
    X_va = X(splits["val"])
    model, _ = train_autoencoder(AutoEncoder(len(FEATURES)), X(splits["train"]), X_va, epochs=15)
    return CheaterDetector.from_validation(prep, model, X_va, budget=0.01)
