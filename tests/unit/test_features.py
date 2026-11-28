"""Preprocessing: a known input produces the expected features."""

import numpy as np
import pytest

from pubg.config import FEATURES
from pubg.features import Preprocessor, build_features
from tests.conftest import TYPICAL, as_frame


def test_known_input_gives_expected_features():
    row = {
        **TYPICAL,
        "playersJoined": 50,
        "kills": 4,
        "headshotKills": 2,
        "killStreaks": 1,
        "damageDealt": 400,
        "walkDistance": 1900,
        "rideDistance": 1000,
        "swimDistance": 100,
        "weaponsAcquired": 6,
        "matchDuration": 1900,
        "killPlace": 5,
        "matchType": "duo-fpp",
    }
    f = build_features(as_frame(row)).iloc[0]
    lobby = (100 - 50) / 100 + 1  # 1.5 for a half-full lobby
    assert f["killsNorm"] == pytest.approx(4 * lobby)
    assert f["damageNorm"] == pytest.approx(400 * lobby)
    assert f["headshotRate"] == pytest.approx(0.5)
    assert f["killStreakRate"] == pytest.approx(0.25)
    assert f["damagePerKill"] == pytest.approx(100)
    assert f["killsPerKm"] == pytest.approx(4 / (1.9 + 0.1))
    assert f["itemsPerKm"] == pytest.approx(6 / (3.0 + 0.1))
    assert f["walkSpeed"] == pytest.approx(1.0)
    assert f["killPlaceNorm"] == pytest.approx(0.1)
    assert (f["isSolo"], f["isDuo"], f["isFPP"]) == (0, 1, 1)


def test_zero_kills_do_not_divide_by_zero():
    f = build_features(as_frame({**TYPICAL, "kills": 0, "headshotKills": 0, "killStreaks": 0})).iloc[0]
    assert f["headshotRate"] == 0 and f["damagePerKill"] == 0 and np.isfinite(f).all()


def test_preprocessor_standardises_on_train_and_keeps_feature_order(players):
    F = build_features(players)
    prep = Preprocessor("standard").fit(F)
    X = prep.transform(F)
    assert X.shape == (len(players), len(FEATURES))
    assert np.abs(X.mean(0)).max() < 1e-3
    assert prep.features == FEATURES


def test_log_mode_and_inverse_round_trip(players):
    F = build_features(players.head(500))
    prep = Preprocessor("log_standard").fit(F)
    back = prep.inverse(prep.transform(F))
    assert np.allclose(back["walkDistance"].values, F["walkDistance"].values, rtol=1e-3, atol=1e-2)


def test_transform_before_fit_fails():
    with pytest.raises(RuntimeError):
        Preprocessor().transform(build_features(as_frame(TYPICAL)))
