"""Frontend (Flask): a moderator form that calls the model API and shows a readable verdict."""

from __future__ import annotations

import os

import requests
from flask import Flask, render_template, request

API_URL = os.getenv("API_URL", "http://localhost:8000")
app = Flask(__name__)

# (name, label, kind, default, help)
FIELDS = [
    ("matchType", "Match type", "select", "squad-fpp", "Queue the player was in"),
    ("playersJoined", "Players in lobby", "int", 96, "10-100"),
    ("matchDuration", "Match duration (s)", "float", 1800, "Typical: 1300-2000"),
    ("kills", "Kills", "int", 2, ""),
    ("headshotKills", "Headshot kills", "int", 0, "Cannot exceed kills"),
    ("killStreaks", "Kill streaks", "int", 1, "Max kills in a short time"),
    ("killPlace", "Kill rank", "int", 30, "1 = most kills in the match"),
    ("damageDealt", "Damage dealt", "float", 175.5, ""),
    ("longestKill", "Longest kill (m)", "float", 45.2, ""),
    ("DBNOs", "Knock-downs", "int", 1, "Always 0 in solo"),
    ("assists", "Assists", "int", 0, ""),
    ("revives", "Revives", "int", 1, ""),
    ("heals", "Heals used", "int", 2, ""),
    ("boosts", "Boosts used", "int", 3, ""),
    ("weaponsAcquired", "Weapons picked up", "int", 5, ""),
    ("walkDistance", "Walk distance (m)", "float", 2400, ""),
    ("rideDistance", "Ride distance (m)", "float", 0, ""),
    ("swimDistance", "Swim distance (m)", "float", 0, ""),
    ("winPlacePerc", "Final placement (0-1)", "float", 0.72, "1 = winner"),
]
MATCH_TYPES = ["squad-fpp", "duo-fpp", "solo-fpp", "squad", "duo", "solo"]

PRESETS = {
    "typical": {f[0]: f[3] for f in FIELDS},
    "aimbot": {
        **{f[0]: f[3] for f in FIELDS},
        "kills": 24,
        "headshotKills": 20,
        "killStreaks": 7,
        "killPlace": 1,
        "damageDealt": 2900,
        "longestKill": 540,
        "DBNOs": 9,
        "winPlacePerc": 1.0,
    },
    "speedhack": {
        **{f[0]: f[3] for f in FIELDS},
        "walkDistance": 19000,
        "weaponsAcquired": 31,
        "kills": 6,
        "headshotKills": 2,
        "killPlace": 4,
        "damageDealt": 720,
        "winPlacePerc": 0.9,
    },
}


def parse_form(form) -> tuple[dict, list[str]]:
    payload, errors = {}, []
    for name, label, kind, _, _ in FIELDS:
        raw = form.get(name, "").strip()
        if raw == "":
            errors.append(f"{label} is required")
            continue
        if kind == "select":
            payload[name] = raw
            continue
        try:
            payload[name] = int(raw) if kind == "int" else float(raw)
        except ValueError:
            errors.append(f"{label} must be a {'whole number' if kind == 'int' else 'number'}")
    return payload, errors


@app.route("/", methods=["GET", "POST"])
def index():
    values = dict(PRESETS.get(request.args.get("preset", "typical"), PRESETS["typical"]))
    result, errors = None, []
    if request.method == "POST":
        values = {k: request.form.get(k, "") for k, *_ in FIELDS}
        payload, errors = parse_form(request.form)
        if not errors:
            try:
                r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                if r.status_code == 200:
                    result = r.json()
                elif r.status_code == 422:
                    errors = [
                        f"{e['field']}: {e['message']}".lstrip(": ").replace("body: ", "")
                        for e in r.json().get("errors", [])
                    ] or ["Invalid input"]
                elif r.status_code == 503:
                    errors = ["The model is still loading (first training run in progress). Try again shortly."]
                else:
                    errors = [f"Model API error ({r.status_code})"]
            except requests.RequestException:
                errors = ["Could not reach the model API. Is the api container running?"]
    return render_template(
        "index.html", fields=FIELDS, match_types=MATCH_TYPES, values=values, result=result, errors=errors
    )


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5001")))
