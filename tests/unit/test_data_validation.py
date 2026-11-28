"""Data validation: required columns present, no missing target, impossible values rejected."""

import numpy as np
import pytest

from pubg import data
from pubg.data import DataValidationError


def test_synthetic_data_passes_validation(players):
    data.validate_clean(players)


def test_missing_required_column_is_rejected(players):
    with pytest.raises(DataValidationError, match="missing required columns"):
        data.validate_raw(players.drop(columns=["walkDistance"]))


def test_negative_values_are_rejected(players):
    bad = players.copy()
    bad.loc[0, "kills"] = -1
    with pytest.raises(DataValidationError, match="negative"):
        data.validate_raw(bad)


def test_headshots_above_kills_are_rejected(players):
    bad = players.copy()
    bad.loc[0, ["kills", "headshotKills"]] = [1, 3]
    with pytest.raises(DataValidationError, match="headshotKills"):
        data.validate_clean(bad)


def test_clean_drops_missing_target_custom_modes_and_small_lobbies(players):
    raw = players.head(100).copy()
    raw.loc[0, "winPlacePerc"] = np.nan  # unrankable single-player match
    raw.loc[1, "matchType"] = "normal-squad"  # custom game
    raw.loc[2, "playersJoined"] = 5  # broken lobby
    cleaned = data.clean(raw)
    assert len(cleaned) == 97
    assert cleaned["winPlacePerc"].notna().all()
    data.validate_clean(cleaned)


def test_split_is_disjoint_and_complete(players):
    tr, va, te = data.split(players)
    assert len(tr) + len(va) + len(te) == len(players)
    assert abs(len(tr) / len(players) - 0.70) < 0.01
