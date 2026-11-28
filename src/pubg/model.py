"""Autoencoder anomaly detector (notebook Sections 6-8) and its MLflow pyfunc wrapper."""

from __future__ import annotations

import json
import random
import time

import mlflow.pyfunc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .cheaters import threshold_for_budget
from .config import SEED
from .features import Preprocessor, build_features

torch.set_num_threads(max(1, torch.get_num_threads()))


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class AutoEncoder(nn.Module):
    """Dense autoencoder: input -> hidden... -> latent -> ...hidden -> input."""

    def __init__(self, d_in: int, hidden=(128, 64, 32), latent: int = 4, dropout: float = 0.0):
        super().__init__()
        enc, d = [], d_in
        for h in hidden:
            enc += [nn.Linear(d, h), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = h
        enc.append(nn.Linear(d, latent))
        dec, d = [], latent
        for h in reversed(hidden):
            dec += [nn.Linear(d, h), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = h
        dec.append(nn.Linear(d, d_in))
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def loss(self, x):
        return ((self(x) - x) ** 2).mean()

    @torch.no_grad()
    def reconstruct(self, X: np.ndarray, bs: int = 65_536) -> np.ndarray:
        self.eval()
        out = [self(torch.from_numpy(X[i : i + bs])).numpy() for i in range(0, len(X), bs)]
        return np.concatenate(out) if out else np.empty_like(X)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Per-row mean squared reconstruction error (the anomaly / suspicion score)."""
        return ((self.reconstruct(X) - X) ** 2).mean(1)


def train_autoencoder(
    model: AutoEncoder,
    X_train: np.ndarray,
    X_val: np.ndarray,
    lr: float = 1e-2,
    batch_size: int = 1024,
    epochs: int = 40,
    patience: int = 5,
    seed: int = SEED,
    on_epoch=None,
) -> tuple[AutoEncoder, dict]:
    """Mini-batch Adam with early stopping on validation loss (real validation players only).

    on_epoch(epoch, train_loss, val_loss) lets the caller log curves to MLflow.
    """
    set_seed(seed)
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, Xv = torch.from_numpy(X_train), torch.from_numpy(X_val)
    best, best_state, wait = np.inf, None, 0
    hist = {"train": [], "val": []}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), batch_size):
            xb = Xt[perm[i : i + batch_size]]
            loss = model.loss(xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            vl = float(model.loss(Xv).item())
        hist["train"].append(tot / len(Xt))
        hist["val"].append(vl)
        if on_epoch:
            on_epoch(ep, hist["train"][-1], vl)
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    hist.update(epochs_run=len(hist["val"]), best_val=best, seconds=time.time() - t0)
    return model, hist


class CheaterDetector:
    """Everything needed to score a raw player-match: preprocessing, network, threshold."""

    def __init__(self, prep: Preprocessor, model: AutoEncoder, threshold: float, reference_scores: np.ndarray):
        self.prep = prep
        self.model = model.cpu().eval()
        self.threshold = float(threshold)
        # 101 quantiles of real-player scores, to turn a score into a readable percentile
        self.score_quantiles = np.quantile(reference_scores, np.linspace(0, 1, 101)).astype(float)

    @classmethod
    def from_validation(cls, prep, model, X_val_real: np.ndarray, budget: float):
        scores = model.score(X_val_real)
        return cls(prep, model, threshold_for_budget(scores, budget), scores)

    def score_raw(self, raw: pd.DataFrame) -> np.ndarray:
        return self.model.score(self.prep.transform(build_features(raw)))

    def predict(self, raw: pd.DataFrame, n_reasons: int = 3) -> pd.DataFrame:
        F = build_features(raw)
        X = self.prep.transform(F)
        R = self.model.reconstruct(X)
        err = (R - X) ** 2
        scores = err.mean(1)
        expected = self.prep.inverse(R)
        actual = F[self.prep.features].reset_index(drop=True)
        pct = np.interp(scores, self.score_quantiles, np.linspace(0, 100, 101))
        reasons = []
        for i in range(len(X)):
            top = np.argsort(-err[i])[:n_reasons]
            reasons.append(
                json.dumps(
                    [
                        {
                            "feature": self.prep.features[j],
                            "actual": round(float(actual.iloc[i, j]), 3),
                            "expected": round(float(expected.iloc[i, j]), 3),
                            "share_of_error": round(float(err[i, j] / max(err[i].sum(), 1e-12)), 3),
                        }
                        for j in top
                    ]
                )
            )
        return pd.DataFrame(
            {
                "suspicion_score": scores.astype(float),
                "threshold": self.threshold,
                "is_flagged": (scores > self.threshold).astype(int),
                "percentile": pct.round(2),
                "reasons": reasons,
            }
        )


class CheaterDetectorPyfunc(mlflow.pyfunc.PythonModel):
    """MLflow wrapper so the registry holds one self-contained, versioned model."""

    def __init__(self, detector: CheaterDetector):
        self.detector = detector

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.detector.predict(model_input)
