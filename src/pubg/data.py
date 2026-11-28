"""Loading, validation, cleaning and splitting of PUBG player-match data."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .config import RAW_COLS, RAW_NUMERIC, SEED, STANDARD_TYPES


class DataValidationError(ValueError):
    """Raised when a raw dataset does not have the shape the pipeline expects."""


# Columns that must exist in the raw Kaggle file (playersJoined is derived, not required).
REQUIRED_RAW = [c for c in RAW_COLS if c != "playersJoined"] + ["matchId"]


def load_raw(path: str, n_sample: int | None = None, seed: int = SEED) -> pd.DataFrame:
    """Load Kaggle's train_V2.csv, add playersJoined, optionally sample rows.

    playersJoined must be computed on the full file (it counts players per match), so the
    sample is taken afterwards.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    header = pd.read_csv(path, nrows=0).columns
    num_cols = [c for c in header if c not in ("Id", "groupId", "matchId", "matchType")]
    df = pd.read_csv(
        path,
        usecols=lambda c: c not in ("Id", "groupId"),
        dtype={**{c: "float32" for c in num_cols}, "matchId": "category", "matchType": "category"},
    )
    validate_raw(df, require_players_joined=False)
    df["playersJoined"] = df.groupby("matchId", observed=True)["matchId"].transform("count").astype("float32")
    df["matchType"] = df["matchType"].astype(str)
    df = clean(df)
    if n_sample and len(df) > n_sample:
        df = df.sample(n=n_sample, random_state=seed)
    return df.drop(columns=["matchId"]).reset_index(drop=True)


def validate_raw(df: pd.DataFrame, require_players_joined: bool = True) -> None:
    """Fail fast on schema problems: missing columns, empty data, impossible values."""
    required = list(REQUIRED_RAW)
    if not require_players_joined:
        required = [c for c in required if c != "playersJoined"]
    if "matchId" not in df.columns:  # already-processed frames (synthetic, production) have no matchId
        required = [c for c in required if c != "matchId"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing required columns: {missing}")
    if len(df) == 0:
        raise DataValidationError("dataset is empty")
    numeric = [c for c in RAW_NUMERIC if c in df.columns and c != "winPlacePerc"]
    if (df[numeric] < 0).any().any():
        bad = [c for c in numeric if (df[c] < 0).any()]
        raise DataValidationError(f"negative values in: {bad}")


def validate_clean(df: pd.DataFrame) -> None:
    """Checks that must hold after cleaning (what the model is trained on)."""
    validate_raw(df)
    if df["winPlacePerc"].isna().any():
        raise DataValidationError("winPlacePerc has missing values after cleaning")
    if not df["matchType"].isin(STANDARD_TYPES).all():
        raise DataValidationError("non-standard match types after cleaning")
    if (df["headshotKills"] > df["kills"]).any():
        raise DataValidationError("headshotKills greater than kills")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook Section 3 cleaning: drop missing target, keep standard queues, lobbies of 10+."""
    out = df.dropna(subset=["winPlacePerc"])
    out = out[out["matchType"].isin(STANDARD_TYPES) & (out["playersJoined"] >= 10)]
    return out.reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = SEED, train: float = 0.70, val: float = 0.15):
    """Random 70/15/15 split into train / validation / test."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n_tr, n_va = int(train * len(df)), int(val * len(df))
    parts = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]
    return tuple(df.iloc[p].reset_index(drop=True) for p in parts)
