# Contributing and team workflow

The grade looks at commit and PR history, so every change goes through this loop.

1. **Branch per change**, named by type: `feat/…`, `fix/…`, `test/…`, `ci/…`, `docs/…`.
   ```bash
   git switch main && git pull
   git switch -c feat/training-flow
   ```
2. **Before pushing**: `make lint` and `make test` (or `ruff check . && ruff format --check . && pytest`).
3. **Open a PR** using the template: what changed and how you tested it.
4. **Review.** This is a solo project, so GitHub won't let the author approve their own PR. Instead, wait for CI to go green, then read your own diff on GitHub's *Files changed* tab. Leave at least one or two real comments (a risk, a follow-up, a design choice and why), and fix or answer each one before merging. If a classmate or TA can review some PRs, even better.
5. **Merge with "Create a merge commit"** (or rebase). **Never squash.** Delete the branch after merging.

## One-time repo settings (repo owner)

* **Settings → General → Pull Requests:** allow merge commits, turn **off** "Allow squash merging".
* **Settings → Branches → Add rule for `main`:** require a pull request, **required approvals = 0** (solo: you can't approve your own PR), require the CI status checks (`lint`, `unit-tests`, `integration-test`, `compose-config`) to pass, block direct pushes.
* **Settings → Actions → General → Workflow permissions:** "Read and write" (so CD can push to GHCR).
* After the first CD run, set each `pubg-mlops-*` package's visibility under your profile → Packages.

## Suggested branch plan

Merge them roughly in this order, because later branches build on earlier ones. Spread them over several days: a history of small, reviewed PRs reads better than everything landing in one evening.

| # | Branch | Contents | Done |
|---|---|---|---|
| 1 | `feat/project-skeleton` | `pyproject.toml`, `.gitignore`, `.env.example`, `Makefile`, `src/pubg/config.py`, notebook |  |
| 2 | `feat/data-and-features` | `src/pubg/data.py`, `features.py`, `synth.py` + `tests/unit/test_data_validation.py`, `test_features.py` |  |
| 3 | `feat/autoencoder-model` | `src/pubg/model.py`, `cheaters.py` + `tests/conftest.py`, `tests/unit/test_model.py` |  |
| 4 | `feat/training-flow` | `training/` (Prefect flow, MLflow tracking, registry), `infra/mlflow/` |  |
| 5 | `feat/model-api` | `api/`, `src/pubg/db.py` + `tests/unit/test_api.py` |  |
| 6 | `feat/frontend` | `frontend/` + `tests/unit/test_frontend.py` |  |
| 7 | `feat/docker-compose` | `docker-compose.yml`, `infra/postgres/`, `.dockerignore` |  |
| 8 | `feat/traffic-simulator` | `simulator/`, `src/pubg/drift.py` |  |
| 9 | `feat/evidently-monitor` | `monitoring/`, `src/pubg/alerts.py` + `tests/unit/test_drift_and_alerts.py` |  |
| 10 | `feat/prometheus-grafana` | `infra/prometheus/`, `infra/grafana/` (dashboard + alerts) |  |
| 11 | `ci/github-actions` | `.github/` + `tests/integration/` |  |
| 12 | `docs/readme-architecture` | `README.md`, `docs/architecture.md`, screenshots |  |

Expect follow-up `fix/…` branches. They are good history and show the review loop working.

## Secrets

Never commit `.env`, credentials or API keys. Locally use `.env` (git-ignored). In CI use GitHub Actions secrets (CD only needs the built-in `GITHUB_TOKEN`). If a secret is committed by mistake, rotate it. Deleting the file afterwards is not enough.
