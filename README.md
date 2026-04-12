# Predictive Maintenance Dashboard

Production-style condition monitoring app for trend analysis, risk classification, and maintenance recommendation workflows.

## Overview

This project combines industrial condition data with a lightweight ML workflow to classify asset health and support early maintenance decisions. It is designed as a practical maintenance analytics tool rather than a "black box AI" demo, with visible data sources, refresh history, and model scoring.

## Business Problem

Maintenance teams often have vibration, temperature, runtime, pressure, or load data, but they still struggle to turn those readings into useful action. Typical questions are:

- Which machine is drifting toward risk?
- Is the current state normal, warning, or critical?
- Which variables influenced the decision most?
- When was the model last refreshed and on what data?

This app creates a more transparent bridge between condition data and maintenance planning.

## What The Application Does

- Accepts mounted or uploaded condition datasets
- Normalizes and validates incoming machine-condition records
- Classifies health states as normal, warning, or critical
- Trains a Random Forest model and displays feature importance
- Stores training history with accuracy, sample count, and data-source metadata

## Tech Stack

- Python
- Streamlit
- Pandas
- Plotly
- Scikit-learn
- SQLAlchemy
- SQLite or PostgreSQL
- Docker, nginx, GitHub Actions

## Architecture Highlights

- Database-backed condition-event and training-run history
- Explicit migration and operational commands through `ops.py`
- Import path for uploaded CSVs and mounted datasets
- Audit logging and deploy-friendly config through environment variables
- Clear separation between demo seeding and production data ingestion

## Architecture Diagram

```mermaid
flowchart LR
    A["Condition Data Feed"] --> B["Predictive Maintenance App"]
    B --> C["Data Validation & Normalization"]
    C --> D["Condition Events DB"]
    D --> E["Model Training"]
    E --> F["Health Classification & Recommendations"]
    E --> G["Training History"]
```

## Why This Is A Strong Portfolio Project

- Shows applied analytics in a realistic industrial context
- Balances engineering practicality with ML instead of overselling "AI"
- Demonstrates model lifecycle thinking through history, scoring, and data-source traceability
- Fits well for maintenance analytics, industrial data, reliability, and operations software roles

## Portfolio Screenshots

![Predictive maintenance dashboard](assets/condition-trends.png)

Additional capture ideas are listed in [assets/README.md](assets/README.md).

## Run Locally

```bash
pip install -r requirements.txt
python3 ops.py migrate
streamlit run app.py
```

## Test

```bash
pip install -r requirements-dev.txt
python3 -m pytest -q
```

## Deploy

```bash
mkdir -p secrets backups logs
cp .env.example .env
docker compose up --build
```

## Operations

```bash
python3 ops.py healthcheck
python3 ops.py backup --output-dir backups
python3 ops.py restore --input backups/<backup-file>
```

## Repo Includes

- `app.py` for the Streamlit dashboard and model workflow
- `ops.py` for migrations, healthchecks, backup, and restore
- `.github/workflows/ci.yml` for CI validation
- `docker-compose.yml` for app, database, and nginx services
- `secrets/README.md` for secret-file setup

## Production Notes

- Import condition data from the UI or mount a CSV feed with `APP_CONDITION_DATA_PATH`
- Training snapshots are persisted in the database with accuracy, feature importance, and data-source metadata
- Use `APP_TRUSTED_AUTH_HEADER` if the app runs behind enterprise SSO

## Still Missing For Live Rollout

- Deployment target and real PostgreSQL secrets: replace the sample secret files and wire the app to your production host or cluster
- TLS and domain: expose the dashboard through HTTPS with managed or mounted certificates and a real DNS entry
- Enterprise SSO wiring: map your IdP headers into `APP_TRUSTED_AUTH_*` if this dashboard should use corporate login
- Monitoring and alerting: export logs, track model refresh failures, and alert when imports or healthchecks break
- Scheduled backups and restore drills: automate `python3 ops.py backup`, push artifacts off-host, and practice restores on staging
- Automatic deployment: extend the CI pipeline with a deploy stage for the chosen runtime
- Live condition data feed: replace mounted CSVs with an ETL job, historian feed, or direct sensor pipeline from the real assets
- Model governance and drift control: add labeled feedback loops, scheduled retraining, model approval, and drift monitoring before using recommendations operationally
- CMMS integration: send warnings or critical recommendations into the maintenance planning system instead of keeping them only in the dashboard
