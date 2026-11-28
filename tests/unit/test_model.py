"""Model vs. baseline and sensible predictions."""

import json

import numpy as np

from pubg import cheaters, features
from tests.conftest import AIMBOT, TYPICAL, as_frame


def test_model_beats_naive_baseline(detector, splits):
    ev = splits["eval_test"]
    res, _ = cheaters.evaluate(detector.score_raw(ev), ev)
    naive_ap = ev["is_cheater"].mean()  # AP of a constant / random score
    assert res["avg_precision"] > 5 * naive_ap
    assert res["roc_auc"] > 0.9


def test_model_beats_single_rule_baseline(detector, splits):
    """The autoencoder should rank cheaters better than 'sort by kills'."""
    ev = splits["eval_test"]
    model_ap = cheaters.evaluate(detector.score_raw(ev), ev)[0]["avg_precision"]
    kills_ap = cheaters.evaluate(ev["kills"].values.astype(float), ev)[0]["avg_precision"]
    assert model_ap > kills_ap


def test_threshold_matches_review_budget(detector, splits):
    real = splits["val"]
    flag_rate = (detector.score_raw(real) > detector.threshold).mean()
    assert 0.005 <= flag_rate <= 0.02  # ~1% of normal players flagged


def test_predictions_are_in_valid_range(detector, splits):
    out = detector.predict(splits["test"].head(200))
    assert (out["suspicion_score"] >= 0).all() and np.isfinite(out["suspicion_score"]).all()
    assert out["percentile"].between(0, 100).all()
    assert set(out["is_flagged"].unique()) <= {0, 1}
    reasons = json.loads(out["reasons"].iloc[0])
    assert len(reasons) == 3 and {"feature", "actual", "expected"} <= set(reasons[0])


def test_more_headshots_move_score_up(detector):
    """Changing one feature moves the prediction the expected way (from a typical ~30% rate upwards)."""
    base = {**TYPICAL, "kills": 10, "killStreaks": 3, "damageDealt": 1100, "killPlace": 2}
    scores = [detector.score_raw(as_frame({**base, "headshotKills": h}))[0] for h in (3, 7, 10)]
    assert scores[0] < scores[1] < scores[2]


def test_more_walking_distance_moves_score_up(detector):
    scores = [detector.score_raw(as_frame({**TYPICAL, "walkDistance": w}))[0] for w in (2400, 12000, 25000)]
    assert scores[0] < scores[1] < scores[2]


def test_typical_player_passes_and_aimbot_is_flagged(detector):
    out = detector.predict(as_frame(TYPICAL, AIMBOT))
    assert out["is_flagged"].tolist() == [0, 1]


def test_injected_cheaters_have_expected_labels(splits):
    ev = splits["eval_val"]
    assert set(ev["cheat_type"]) == {"real", "aimbot", "esp", "speed_loot"}
    assert (ev.loc[ev.cheat_type != "real", "is_cheater"] == 1).all()
    f = features.build_features(ev)
    assert (
        f.loc[ev.cheat_type == "aimbot", "headshotRate"].median()
        > f.loc[ev.cheat_type == "real", "headshotRate"].median()
    )
