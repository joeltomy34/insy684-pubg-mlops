"""Traffic simulator (Locust).

Replays the unseen test pool written by the training flow (real held-out players plus
~1% injected synthetic cheaters), sends each one to /predict, then posts the true label to
/feedback so the monitor can compute precision/recall.

Drift: set --drift true (Locust web UI field, or LOCUST_DRIFT=true) to simulate a game patch
that changes normal behaviour (see pubg.drift). --drift-intensity scales it (default 1.0).
About 2% of requests are deliberately invalid so error handling shows on the dashboard.
"""

from __future__ import annotations

import logging
import os
import random
import time

import pandas as pd
from locust import HttpUser, between, events, task

from pubg.config import RAW_COLS
from pubg.drift import apply_patch_drift

POOL_PATH = os.getenv("SIMULATION_POOL", "/shared/simulation_pool.csv")
POOLS: dict[str, list[dict]] = {}


@events.init_command_line_parser.add_listener
def _(parser):
    parser.add_argument(
        "--drift",
        type=str,
        env_var="LOCUST_DRIFT",
        default="false",
        choices=["true", "false"],
        include_in_web_ui=True,
        help="Inject game-patch drift",
    )
    parser.add_argument(
        "--drift-intensity",
        type=float,
        env_var="LOCUST_DRIFT_INTENSITY",
        default=1.0,
        include_in_web_ui=True,
        help="0 = none, 1 = full patch effect",
    )
    parser.add_argument(
        "--invalid-share",
        type=float,
        env_var="LOCUST_INVALID_SHARE",
        default=0.02,
        include_in_web_ui=True,
        help="Share of deliberately invalid requests",
    )


def _load_pool(intensity: float) -> list[dict]:
    key = f"drift={intensity}"
    if key not in POOLS:
        for _ in range(360):  # the pool appears after the first training run (<= 30 min)
            if os.path.exists(POOL_PATH):
                break
            time.sleep(5)
        df = pd.read_csv(POOL_PATH)
        if intensity > 0:
            df = apply_patch_drift(df, intensity=intensity, seed=7)
        int_cols = [
            "kills",
            "headshotKills",
            "killStreaks",
            "killPlace",
            "DBNOs",
            "assists",
            "revives",
            "heals",
            "boosts",
            "weaponsAcquired",
            "playersJoined",
            "roadKills",
            "teamKills",
            "vehicleDestroys",
        ]
        df[int_cols] = df[int_cols].round().astype(int)
        df["killPlace"] = df[["killPlace", "playersJoined"]].min(axis=1)
        POOLS[key] = df[RAW_COLS + ["is_cheater", "cheat_type"]].to_dict("records")
    return POOLS[key]


class Player(HttpUser):
    wait_time = between(0.1, 0.5)

    def on_start(self):
        opts = self.environment.parsed_options
        self.drift = str(opts.drift).lower() == "true"
        logging.info("user started: drift=%s intensity=%s", self.drift, opts.drift_intensity)
        self.pool = _load_pool(opts.drift_intensity if self.drift else 0.0)
        self.invalid_share = opts.invalid_share

    @task
    def predict(self):
        row = dict(random.choice(self.pool))
        label, cheat_type = int(row.pop("is_cheater")), row.pop("cheat_type")
        if random.random() < self.invalid_share:
            row["headshotKills"] = row["kills"] + 5  # impossible -> 422
            self.client.post("/predict", json=row, name="/predict (invalid)")
            return
        with self.client.post("/predict", json=row, name="/predict", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}")
                return
            request_id = r.json()["request_id"]
        self.client.post(
            "/feedback",
            json={"request_id": request_id, "is_cheater": bool(label), "cheat_type": cheat_type},
            name="/feedback",
        )
