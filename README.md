# PUBG Cheater Detection: an end-to-end MLOps system

**INSY 684 final project.** An autoencoder flags suspicious *PUBG* player-matches (aimbots, ESP/wallhacks, speed and loot hacks). Around it is a full production loop: orchestrated training, experiment tracking, a model registry, a containerised API and frontend, monitoring under simulated traffic, and drift-triggered retraining.

![CI](https://github.com/joeltomy34/insy684-pubg-mlops/actions/workflows/ci.yml/badge.svg) ![CD](https://github.com/joeltomy34/insy684-pubg-mlops/actions/workflows/cd.yml/badge.svg)


---

## 1. Problem

Cheaters ruin online games, but studios can only review a small share of players by hand. The Kaggle *PUBG Finish Placement Prediction* data (4.4M player-matches) has **no cheater labels**. So the model is an **autoencoder** trained on regular matchmaking games to learn what *normal* play looks like. Its **reconstruction error** becomes a suspicion score.

* **Decision rule.** Flag the top **1%** of normal players (a moderation team's review budget). The threshold is set on real validation players only.
* **Evaluation.** Real held-out players plus about 1% **synthetic cheaters** from three archetypes (aimbot, ESP, speed/loot). Metrics are average precision (main), ROC-AUC, and recall/precision at the 1% budget.
* **Model.** Taken from the MGSC 673 deep-learning project (see `notebooks/`). Best configuration: 22 features, encoder 128-64-32, 4-dimensional bottleneck, Adam lr 0.01, standard scaling. On the notebook's test set it scored **AP 0.864 vs 0.764** for an Isolation Forest baseline, catching 68% of the subtle ESP cheaters vs 56%.

**Why MLOps matters here.** A game patch changes what normal play looks like: bigger maps, faster vehicles, more loot. The old model then flags honest players. This repo simulates exactly that drift, detects it, alerts, and retrains automatically.

## 2. Architecture

```mermaid
flowchart LR
    K[(Kaggle CSV)] --> TR[trainer<br/>Prefect flow]
    PF[Prefect server] -- runs --> TR
    TR -- runs, params, metrics --> ML[MLflow tracking]
    TR -- register + @champion --> REG[(MLflow registry)]
    TR -- reference + unseen pool --> SH[(shared volume)]
    U((User)) --> FE[Frontend Flask]
    FE -- POST /predict --> API[Model API FastAPI]
    API -- load champion --> REG
    API -- log predictions --> PG[(PostgreSQL)]
    SH --> SIM[Locust simulator<br/>+ drift switch] -- /predict, /feedback --> API
    SH --> MON[Evidently monitor]
    PG --> MON -- drift + quality metrics --> PG
    MON -- sustained drift: retrain --> PF
    PR[Prometheus] -- scrape /metrics --> API
    GR[Grafana dashboards + alerts] --> PR & PG
```

The full diagram, and the step-by-step path of one request from the frontend to the model, are in [`docs/architecture.md`](docs/architecture.md).

## 3. Run it locally

**Requirements:** Docker Desktop (give it **at least 6 GB of memory**: Settings → Resources), and git.

```bash
git clone https://github.com/joeltomy34/insy684-pubg-mlops.git && cd insy684-pubg-mlops
cp .env.example .env               # then edit the passwords in .env
# Optional but recommended: put Kaggle's train_V2.csv in data/raw/  (see "Data" below)
docker compose up -d --build       # or: make up
```

The first start builds the images (about 5–10 min), then the trainer runs the training flow once (about 3–6 min on a laptop). Follow it with `docker compose logs -f trainer`. When the API reports `model_loaded: true`, everything is live:

| What | URL | Login |
|---|---|---|
| Frontend (the form) | http://localhost:5001 | |
| Model API docs (Swagger) | http://localhost:8000/docs | |
| MLflow (experiments, registry) | http://localhost:5050 | |
| Prefect (flow runs, deployment) | http://localhost:4200 | |
| Locust (traffic + drift switch) | http://localhost:8089 | |
| Grafana (dashboard, alerts) | http://localhost:3000 | from `.env` |
| Prometheus | http://localhost:9090 | |

**Teardown**

```bash
docker compose down        # stop, keep models / runs / predictions
docker compose down -v     # stop and delete all volumes (fresh start next time)
```

### Data

Download `train_V2.csv` from https://www.kaggle.com/c/pubg-finish-placement-prediction/data (sign in and accept the competition rules) and save it as `data/raw/train_V2.csv`. The file is git-ignored and is **never** committed. The trainer cleans it (standard queues only, lobbies of 10+ players) and samples `TRAIN_SAMPLE` rows (default 150,000).

> If the file is missing, the trainer falls back to a **synthetic PUBG-like generator** (`src/pubg/synth.py`), so the stack still starts and CI can run. The training run is tagged `data_source=synthetic` in MLflow. Use the real file for the results and screenshots you report.

## 4. Demo: normal traffic, then drift

1. **Normal traffic.** The simulator starts on its own (5 users, about 15 requests/s). It replays *unseen* held-out players (about 1% are injected cheaters), sends the true label to `/feedback`, and sends about 2% deliberately invalid requests so error handling shows up. After a few minutes Grafana shows a flag rate of about 2%, drift share near 0, and precision/recall for the window.
2. **Inject drift.** Either open Locust (http://localhost:8089), click *Stop*, start a new test with **drift = true**, or run `make drift` (that is `LOCUST_DRIFT=true docker compose up -d --force-recreate simulator`). The drift simulates a game patch: players walk about 2× further, ride further, pick up more weapons and heals, and matches are shorter.
3. **What you see.**
   - Within about 1 minute, *Share of drifted columns* jumps above the 0.5 line and the *Dataset drift* tile turns red.
   - *Flag rate* rises far above the 1% budget, because honest players are now flagged, and precision falls.
   - The Grafana alerts **Data drift detected** and **Flag rate far above review budget** fire (Alerting → Alert rules).
   - After 2 drifted windows the monitor **triggers retraining** (Prefect UI: a run named `drift-retrain-…`; Grafana: *Retraining events* table, purple annotation, **Automatic retraining triggered** alert).
   - The flow retrains on recent traffic, which is unlabelled and therefore suits the autoencoder, plus the original data. It registers version *n+1* and promotes it to `@champion`. The API hot-swaps it within about 20 s. Drift share and flag rate return to normal under the new model version.
4. `make normal` switches traffic back.

### Screenshots

| Normal traffic | After drift is injected |
|---|---|
| ![normal](docs/screenshots/dashboard_normal.png) | ![drift](docs/screenshots/dashboard_drift.png) |

| Alert firing | Retraining run in Prefect (triggered by the monitor) |
|---|---|
| ![alert](docs/screenshots/alert_firing.png) | ![prefect](docs/screenshots/prefect_retrain.png) |

| After automatic retraining (model v2, drift resolved) | MLflow experiments |
|---|---|
| ![recovered](docs/screenshots/dashboard_recovered.png) | ![mlflow](docs/screenshots/mlflow_runs.png) |

## 5. Tools and what each one does here

| Tool | Role in this project | Where |
|---|---|---|
| **docker-compose** | Starts all 10 services, their dependencies and health checks with one command | `docker-compose.yml` |
| **Prefect** | Orchestrates training as a flow of tasks (load → validate → prepare → baseline → 4 candidates → register → publish monitoring assets). It is served as a deployment so the monitor or the UI can start retraining runs | `training/flow.py`, `training/serve.py` |
| **MLflow** | Tracks every run (parent pipeline run plus nested runs per model), with parameters, per-epoch train/val loss, validation and test metrics, and the threshold. Holds the **model registry** (`pubg-cheater-detector`) with the `@champion` alias and a quality-gate tag | `training/flow.py` |
| **FastAPI** | Model API: `/predict` (Pydantic validation, readable verdict and reasons), `/feedback`, `/health`, `/metrics`, `/model/reload`. Loads `@champion` from the registry and polls for new versions | `api/app/` |
| **Flask** | Frontend container with an input form and presets (typical / aimbot / speed hack). It calls the API and shows the verdict, percentile, score vs threshold and top three reasons. Handles bad input and API outages with friendly messages | `frontend/` |
| **Locust** | Traffic simulator. It replays unseen test players and injected cheaters, has a **drift switch** and intensity setting (also in its web UI), and sends some invalid requests | `simulator/locustfile.py` |
| **Evidently** | Every 30 s: data drift (13 columns: raw stats plus the model score) and classification quality (precision, recall, F1 against ground truth) on the latest 500 predictions vs the reference | `monitoring/monitor.py` |
| **PostgreSQL** | Separate databases for MLflow, Prefect and monitoring. Tables: `predictions`, `feedback`, `monitoring_metrics`, `feature_drift`, `retraining_events` | `src/pubg/db.py`, `infra/postgres/` |
| **Prometheus** | Scrapes the API's `/metrics` every 5 s: request count by status, latency histogram, errors by type, predictions by verdict, score histogram, model version | `infra/prometheus/` |
| **Grafana** | Provisioned **as code**: data sources, a 22-panel dashboard (`build_dashboard.py` generates the JSON) and 5 alert rules (drift, flag rate, retraining, error rate, latency) | `infra/grafana/` |
| **GitHub Actions** | **CI** on every PR: ruff lint and format check, unit tests, a build of the API image with an integration test against the running container, and a compose config check. **CD** on merge to `main`: builds 6 images and pushes them to GHCR | `.github/workflows/` |

**Retraining policy** (`src/pubg/alerts.py`): a window counts as drifted if the drift share is ≥ 0.5 **or** the flag rate is ≥ 5%. Retraining starts after **2 consecutive** drifted windows, with a 10-minute cooldown. The quality gate promotes a new version only if its test AP is more than 3× the naive baseline and within 0.05 of the Isolation Forest.

## 6. Tests

```bash
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu && pip install --no-deps -e .
pytest                 # 39 unit tests (about 10 s)
make integration       # builds the API image, starts the container, sends requests
```

| Area | File | What it checks |
|---|---|---|
| Data validation | `tests/unit/test_data_validation.py` | Required columns present, no missing target after cleaning, negative and impossible values rejected, custom modes and small lobbies removed |
| Preprocessing | `tests/unit/test_features.py` | A hand-computed input gives the expected engineered features; no divide-by-zero; scaler fitted on train only; inverse round-trip |
| Model vs baseline | `tests/unit/test_model.py` | AP above 5× the naive baseline and above a "sort by kills" rule; threshold matches the 1% budget |
| Sensible predictions | `tests/unit/test_model.py` | Scores are non-negative and finite; more headshots or more walking raises the score; a typical player passes and an aimbot profile is flagged |
| Drift and alert logic | `tests/unit/test_drift_and_alerts.py` | Evidently finds no drift on fresh same-distribution data; injected drift is flagged and triggers retraining; a single window or the cooldown blocks it |
| API and frontend | `tests/unit/test_api.py`, `test_frontend.py` | 200 with a readable verdict; 422 with messages for bad input; 503 before a model loads; metrics exposed; frontend error handling |
| **Integration** | `tests/integration/test_api_container.py` | Starts the **API container** with a trained model and sends it valid and invalid requests |

## 7. Repository layout

```
src/pubg/          shared library: config, data, features, cheaters, model, drift, db, alerts, synth
training/          Prefect flow + container entrypoint
api/               FastAPI model service
frontend/          Flask UI
simulator/         Locust traffic generator
monitoring/        Evidently monitor + retrain trigger
infra/             postgres init, prometheus, grafana (datasources, dashboard, alerts), mlflow image
tests/             unit + integration
docs/              architecture diagram, screenshots
notebooks/         original model-development notebook (MGSC 673)
.github/           CI, CD, PR template
```

## 8. Team workflow

See [`CONTRIBUTING.md`](CONTRIBUTING.md): one feature branch per change, a PR with a description and testing notes, self-review comments on every PR (solo project, see below), and merge commits only (no squash). `main` is protected and CI must pass before merging.

## 9. Limitations

* There are no real cheater labels. Detection quality is measured on *synthetic* cheaters, so subtle "closet" cheaters may be missed.
* In the simulator, ground truth arrives right after each prediction. In reality, moderator decisions arrive days later.
* Retraining on recent traffic assumes most of it is honest. Confirmed cheaters (feedback = 1) are excluded first.
* Secrets come from a git-ignored `.env`. A real deployment would use a secrets manager.
