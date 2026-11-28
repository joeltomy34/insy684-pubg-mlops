"""Constants shared by every service (training, API, monitor, simulator).

Values come from the MGSC 673 notebook (PUBG_Cheater_Detection.ipynb), where the final
configuration was selected on validation average precision.
"""

import os

SEED = 42

# The six regular matchmaking queues. Custom/event modes (normal-*, crash*, flare*) are dropped.
STANDARD_TYPES = ["solo", "duo", "squad", "solo-fpp", "duo-fpp", "squad-fpp"]

# Raw player-match columns the model needs (Kaggle train_V2.csv names).
RAW_NUMERIC = [
    "assists",
    "boosts",
    "damageDealt",
    "DBNOs",
    "headshotKills",
    "heals",
    "killPlace",
    "kills",
    "killStreaks",
    "longestKill",
    "matchDuration",
    "revives",
    "rideDistance",
    "roadKills",
    "swimDistance",
    "teamKills",
    "vehicleDestroys",
    "walkDistance",
    "weaponsAcquired",
    "winPlacePerc",
    "playersJoined",
]
RAW_COLS = RAW_NUMERIC + ["matchType"]

# Every engineered feature (Section 3 of the notebook).
ALL_FEATURES = [
    "killsNorm",
    "damageNorm",
    "headshotRate",
    "killStreakRate",
    "damagePerKill",
    "killsPerKm",
    "itemsPerKm",
    "walkSpeed",
    "killPlaceNorm",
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
    "winPlacePerc",
    "isSolo",
    "isDuo",
    "isFPP",
]

# Rare but legitimate activities that are not cheat signatures (notebook Section 7.7).
NON_CHEAT = ["swimDistance", "roadKills", "teamKills", "vehicleDestroys"]

# Final feature set: "without non-cheat activities" (22 features).
FEATURES = [f for f in ALL_FEATURES if f not in NON_CHEAT]

# Skewed, non-negative features that get log1p when preprocessing mode is "log_standard".
LOG_FEATS = [
    "killsNorm",
    "damageNorm",
    "damagePerKill",
    "killsPerKm",
    "itemsPerKm",
    "walkSpeed",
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
]

ARCHETYPES = ["aimbot", "esp", "speed_loot"]

# Share of real players flagged for review (sets the decision threshold).
REVIEW_BUDGET = 0.01

# Columns the monitor checks for drift (raw inputs a moderator would recognise + the model score).
MONITORED_FEATURES = [
    "kills",
    "headshotKills",
    "damageDealt",
    "longestKill",
    "walkDistance",
    "rideDistance",
    "weaponsAcquired",
    "heals",
    "boosts",
    "matchDuration",
    "killPlace",
    "winPlacePerc",
]

MODEL_NAME = os.getenv("MODEL_NAME", "pubg-cheater-detector")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "pubg-cheater-detection")
