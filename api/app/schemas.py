"""Request / response models. Validation here is the API's first line of defence against bad input."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

MatchType = Literal["solo", "duo", "squad", "solo-fpp", "duo-fpp", "squad-fpp"]


class PlayerMatch(BaseModel):
    """One player's end-of-match statistics (Kaggle PUBG column names)."""

    matchType: MatchType = Field(description="Queue type")
    playersJoined: int = Field(ge=10, le=100, description="Players in the lobby")
    matchDuration: float = Field(ge=60, le=4000, description="Match length in seconds")
    kills: int = Field(ge=0, le=100)
    headshotKills: int = Field(ge=0, le=100)
    killStreaks: int = Field(ge=0, le=100)
    killPlace: int = Field(ge=1, le=100, description="Rank by kills in the match (1 = most)")
    damageDealt: float = Field(ge=0, le=10000)
    longestKill: float = Field(ge=0, le=2000, description="Metres")
    DBNOs: int = Field(ge=0, le=100, description="Enemies knocked down")
    assists: int = Field(ge=0, le=100)
    revives: int = Field(ge=0, le=100)
    heals: int = Field(ge=0, le=200)
    boosts: int = Field(ge=0, le=200)
    weaponsAcquired: int = Field(ge=0, le=300)
    walkDistance: float = Field(ge=0, le=30000, description="Metres")
    rideDistance: float = Field(ge=0, le=60000, description="Metres")
    swimDistance: float = Field(ge=0, le=5000, description="Metres")
    winPlacePerc: float = Field(ge=0, le=1, description="Final placement percentile, 1 = winner")
    roadKills: int = Field(default=0, ge=0, le=100)
    teamKills: int = Field(default=0, ge=0, le=100)
    vehicleDestroys: int = Field(default=0, ge=0, le=100)

    @model_validator(mode="after")
    def consistent(self):
        if self.headshotKills > self.kills:
            raise ValueError("headshotKills cannot exceed kills")
        if self.killStreaks > self.kills:
            raise ValueError("killStreaks cannot exceed kills")
        if self.killPlace > self.playersJoined:
            raise ValueError("killPlace cannot exceed playersJoined")
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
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
            }
        }
    }


class Reason(BaseModel):
    feature: str
    label: str
    actual: float
    expected: float
    share_of_error: float


class Prediction(BaseModel):
    request_id: str
    model_version: str | None
    suspicion_score: float
    threshold: float
    is_flagged: bool
    verdict: str
    percentile: float = Field(description="Score is higher than this % of normal players")
    reasons: list[Reason]
    latency_ms: float


class Feedback(BaseModel):
    request_id: str
    is_cheater: bool
    cheat_type: str | None = None
