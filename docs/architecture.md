# Architecture

Diagram as code (Mermaid). GitHub renders it automatically. Solid arrows: calls/data flow at run time. Dotted: CI/CD.

```mermaid
flowchart LR
    subgraph Data
        K[(Kaggle train_V2.csv<br/>data/raw)]
    end

    subgraph Training["Training (Prefect)"]
        PF[Prefect server<br/>:4200]
        TR["trainer container<br/>pubg-training-flow:<br/>load → validate → features →<br/>inject cheaters → baseline +<br/>4 autoencoders → register"]
    end

    subgraph Tracking["Tracking & registry"]
        ML[MLflow server<br/>:5000]
        REG[(Model registry<br/>pubg-cheater-detector<br/>@champion)]
    end

    subgraph Serving
        FE[Frontend<br/>Flask :5001]
        API[Model API<br/>FastAPI :8000]
    end

    subgraph Monitoring
        SIM[Traffic simulator<br/>Locust :8089<br/>+ drift switch]
        PG[(PostgreSQL<br/>predictions · feedback ·<br/>Evidently metrics)]
        MON[Monitor<br/>Evidently]
        PR[Prometheus<br/>:9090]
        GR[Grafana<br/>:3000<br/>dashboards + alerts]
    end

    SH[(shared volume<br/>reference.csv ·<br/>simulation_pool.csv)]

    K --> TR
    PF -- schedules / runs flow --> TR
    TR -- params, metrics, loss curves --> ML
    TR -- register + promote --> REG
    REG --- ML
    TR -- reference data + unseen test pool --> SH

    User((Moderator)) -- fills form --> FE
    FE -- POST /predict --> API
    API -- loads @champion, hot-swaps new versions --> REG
    API -- prediction JSON --> FE
    API -- log inputs + score --> PG

    SH -- unseen players --> SIM
    SIM -- POST /predict, /feedback --> API

    SH -- reference --> MON
    PG -- latest window --> MON
    MON -- drift + quality metrics --> PG
    MON -- sustained drift: create flow run --> PF

    PR -- scrape /metrics --> API
    GR -- query --> PR
    GR -- query --> PG

    subgraph CICD["GitHub Actions"]
        CI[CI on every PR:<br/>ruff + pytest + API container test]
        CD[CD on merge to main:<br/>build 6 images → GHCR]
    end
    CI -.-> API
    CD -.-> GHCR[(ghcr.io)]
```

## Path of one user request

1. The moderator submits the form on the **frontend** (`:5001`).
2. The frontend validates types and sends `POST /predict` to the **API** container (`http://api:8000`). It never loads the model itself.
3. The API validates the input with Pydantic (bad input gets a 422 with readable messages). It runs the `@champion` model it loaded from the **MLflow registry**, then returns the score, verdict and top reasons.
4. In the background the API logs the inputs and score to **PostgreSQL** and updates its **Prometheus** counters and histograms.
5. Every 30 s the **monitor** compares the latest 500 predictions with the reference data using **Evidently**, and writes the results to PostgreSQL. **Grafana** shows them and fires alerts.
6. If drift is sustained for 2 windows, the monitor starts the **Prefect** deployment `pubg-training-flow/pubg-training` with `use_production_data=true`. The new model is registered and promoted, the API hot-swaps it within about 20 s, and the dashboard returns to normal.
