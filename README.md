# AAVAIL — Revenue Forecasting & ML Deployment

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Flask](https://img.shields.io/badge/API-Flask-black?logo=flask)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange?logo=scikitlearn)
![Docker](https://img.shields.io/badge/Deployment-Docker-blue?logo=docker)

An end-to-end machine learning workflow for forecasting revenue over the next 30 days, developed for the IBM AI Enterprise Workflow capstone.

**Maintainer:** Deepanshu

## Table of Contents

- [Business Objective](#business-objective)
- [Architecture](#architecture)
- [Dataset and Feature Engineering](#dataset-and-feature-engineering)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model Development and Evaluation](#model-development-and-evaluation)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Monitoring](#monitoring)
- [Docker Deployment](#docker-deployment)
- [Peer Review Checklist](#peer-review-checklist)
- [Limitations and Credits](#limitations-and-credits)

## Business Objective

AAVAIL needs reliable revenue forecasts to support managerial planning and executive decision-making. The application predicts total revenue for a 30-day period beginning on a specified date, either for an individual country or across all countries combined.

The project covers data ingestion, exploratory analysis, feature engineering, model selection, API serving, testing and post-deployment evaluation.

### Working hypotheses

- Recent revenue is informative about future revenue.
- Purchase frequency and stream views may improve forecasting accuracy.
- Calendar month may capture seasonal changes in activity.

## Architecture

```mermaid
flowchart TD
    A[Official JSON data] --> B[Automated ingestion]
    B --> C[Daily country-level aggregation]
    C --> D[Historical feature engineering]
    D --> E[Chronological validation]
    E --> F[Baseline / Random Forest / Gradient Boosting]
    F --> G[Model selection and refitting]
    G --> H[Serialized model artifacts]
    H --> I[Flask REST API]
    I --> J[Prediction logs and drift flags]
    H --> K[Production-period evaluation]
    L[Isolated unit tests] --> I
    M[Docker image configuration] --> I
```

### Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Visualization | Matplotlib |
| Model persistence | Joblib |
| REST API | Flask |
| Testing | unittest |
| Deployment configuration | Docker |

## Dataset and Feature Engineering

The project uses the original JSON data from the [official AAVAIL capstone repository](https://github.com/aavail/ai-workflow-capstone), bundled in `data/official.zip`. Training and production data are processed separately.

The ingestion function normalizes inconsistent field names, constructs transaction dates, converts numeric fields and aggregates revenue, stream views and purchase counts by country and day. Missing calendar days are filled with zero during time-series construction.

| Feature | Description |
|---|---|
| Revenue | Trailing 7-, 30- and 90-day sums |
| Stream views | Trailing 7-, 30- and 90-day sums |
| Purchases | Trailing 7-, 30- and 90-day counts |
| Month | Calendar month of the forecast date |
| Target | Revenue over the 30 days beginning on the forecast date |

Historical features exclude the forecast date itself to avoid using future observations. Additional information such as promotions, pricing changes and complete customer identifiers could support future improvements.

## Exploratory Data Analysis

### Revenue trends

The trailing 30-day revenue series illustrates changes in business activity over time.

![Revenue trends](reports/revenue.png)

### Revenue by country

The country-level analysis identifies the largest markets by historical revenue.

![Country revenue](reports/countries.png)

## Model Development and Evaluation

Three approaches are compared independently for each country and the combined series:

| Approach | Configuration |
|---|---|
| Persistence baseline | Previous 30 days of revenue |
| Random Forest | 20 estimators, maximum depth 6 |
| Gradient Boosting | 30 estimators, maximum depth 2 |

An approximately 80/20 chronological split with a 29-day gap between training and validation forecast dates prevents overlapping target windows across the split. Models are ranked by validation RMSE, and the selected learned model, where applicable, is refitted on all eligible training observations.

### Validation results — all countries

| Model | RMSE | MAE |
|---|---:|---:|
| **Persistence baseline** | **28,809.34** | **24,266.64** |
| Random Forest | 65,291.00 | 60,751.89 |
| Gradient Boosting | 47,278.08 | 42,699.80 |

Lower values are better. The persistence baseline performed best for the combined series; the system therefore retains it for that scope rather than deploying a less accurate learned model. Country-specific results are available in the full metrics file.

![Baseline and model comparison](reports/comparison.png)

See [full evaluation metrics](reports/metrics.csv) and the [summary report](reports/summary.md).

## Project Structure

```text
revenue_capstone/
├── data/
│   └── official.zip
├── reports/
│   ├── summary.md
│   ├── metrics.csv
│   ├── production_monitor.csv
│   ├── tests.txt
│   ├── revenue.png
│   ├── countries.png
│   └── comparison.png
├── tests/
│   └── test_core.py
├── app.py
├── model.py
├── prepare.py
├── monitor.py
├── run_tests.py
├── daily_train.csv
├── daily_production.csv
├── models.joblib
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Getting Started

Run the following commands from the directory containing `app.py`.

### 1. Set up the environment

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 2. Prepare data and train models

Prepared datasets and model artifacts are already included. To regenerate them and the evaluation charts:

```bash
python prepare.py
python monitor.py
```

### 3. Run tests and start the API

```bash
python run_tests.py
python app.py
```

The service listens on `http://localhost:8080`.

## API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/predict` | Generate a 30-day revenue forecast |
| POST | `/train` | Retrain models using the prepared training dataset |
| GET | `/logfile` | Retrieve recorded prediction events |

### Country-specific forecast

```bash
curl -X POST http://localhost:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"country":"United Kingdom","date":"2019-08-01"}'
```

### Forecast across all countries

```bash
curl -X POST http://localhost:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"country":"all","date":"2019-08-01"}'
```

The response contains `country`, `date`, `prediction`, `model` and `drift`. Invalid countries and unsupported dates are rejected. A forecast requires at least 90 days of historical data and cannot start later than the day after the latest training observation.

### Retraining and logs

```bash
curl -X POST http://localhost:8080/train
curl http://localhost:8080/logfile
```

## Testing

Run the complete test suite using a single command:

```bash
python run_tests.py
```

| Test | Coverage | Recorded result |
|---|---|---|
| `test_model` | Model persistence and prediction | Passed |
| `test_country` | Country-specific prediction | Passed |
| `test_invalid` | Unknown country rejection | Passed |
| `test_logging` | Prediction log creation and timestamp | Passed |
| `test_api` | HTTP prediction, invalid input and logfile endpoints | Skipped — Flask unavailable |

Tests use temporary directories and generated test data to avoid modifying production models or logs. The recorded execution is available in [tests.txt](reports/tests.txt). Install all dependencies and rerun to verify the HTTP test.

## Monitoring

Each successful API prediction is written to `predictions.jsonl` with its timestamp, country, forecast date, selected model, predicted revenue, drift flag and runtime.

The drift check flags trailing 30-day revenue that differs from the training mean by more than three standard deviations (with a minimum standard deviation of one). This is a simple monitoring heuristic, not proof of model degradation.

Run the offline production evaluation with:

```bash
python monitor.py
```

It evaluates weekly forecast dates on the separate production period using earlier observations and compares predictions against realized 30-day revenue.

| Scope | Production-period MAE |
|---|---:|
| United Kingdom | 54,552.1 |
| All countries | 59,692.8 |

See [production monitoring results](reports/production_monitor.csv).

## Docker Deployment

The Dockerfile packages the application, dependencies, data, models and tests. It runs the test suite during image construction.

```bash
docker build -t aavail-forecast .
docker run --rm -p 8080:8080 aavail-forecast
```

Docker was unavailable in the original execution environment, so a successful image build and container startup have not yet been verified.

## Peer Review Checklist

| Requirement | Evidence | Status |
|---|---|---|
| API unit tests | `tests/test_core.py` | Included; execution pending |
| Model unit tests | `tests/test_core.py` | Passed |
| Logging unit tests | `tests/test_core.py` | Passed |
| Single test runner | `run_tests.py` | Four passed, one skipped |
| Performance monitoring | `monitor.py`, `app.py` | Implemented |
| Isolated read/write tests | Temporary directories in `tests/test_core.py` | Implemented |
| Country and combined predictions | `model.py`, `app.py` | Core tested; HTTP pending |
| Automated ingestion | `model.py`, `prepare.py` | Implemented |
| Multiple model comparison | `reports/metrics.csv` | Completed |
| EDA visualizations | `reports/revenue.png`, `reports/countries.png` | Generated |
| Docker containerization | `Dockerfile` | Configured; build unverified |
| Baseline comparison visualization | `reports/comparison.png` | Generated |

## Limitations and Credits

- Overlapping validation forecast windows mean individual errors are not independent.
- Hyperparameter search is limited; the baseline is the available comparison standard.
- The API is a local demonstration, not a hardened public production service.
- Full HTTP testing and Docker runtime verification remain outstanding.
- Scheduled retraining and continuous monitoring are not implemented; retraining and offline monitoring can be triggered manually.

**Maintainer:** Deepanshu  
**Data and assignment guidance:** [IBM AAVAIL AI Workflow Capstone](https://github.com/aavail/ai-workflow-capstone)  
**Development:** AI-assisted implementation for educational purposes.
