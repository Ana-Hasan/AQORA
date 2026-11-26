# AQORA

AQORA is a browser based air quality forecaster and daily health planner for Indian cities. The repository is scaffolded as a JavaScript monorepo with a React/Vite client, an Express API, a FastAPI ML service, and an offline Python training workspace.

## Architecture

```mermaid
flowchart LR
    Browser[Web browser] --> Frontend[Responsive React + Vite SPA]
    Frontend -->|REST /api| API[Node.js + Express]
    API -->|Forecasts, history, model info| ML[Python + FastAPI]
    API <--> DB[(MongoDB<br/>Mongoose prediction cache/history)]
    ML --> Models[Trained scikit-learn / XGBoost models<br/>joblib artifacts]
    ML --> Data[Cleaned AQI reference data]
    Training[Offline CLI training<br/>/ml] --> Data
    Training --> Models
    Training --> Reports[Saved metrics, plots, and reports<br/>/ml/reports]
    API --> Reports
```

## Requirements

- Node.js 20 or newer and npm
- Python 3.10 or newer
- MongoDB is required for forecast caching and stored forecast history. Health, city trends, and saved model reports do not use the prediction-history collection.

## Setup

From the repository root:

```bash
npm install
```

Create local environment files from the examples if you need to customize ports or URLs:

```bash
cp client/.env.example client/.env
cp server/.env.example server/.env
cp ml-service/.env.example ml-service/.env
```

Create and install the Python environment:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the application

With the Python environment activated, run from the repository root:

```bash
npm run dev
```

The root command first frees ports 5173 (Vite), 3001 (Express), and 8000 (FastAPI), then starts all services together. Open <http://127.0.0.1:5173>. The dashboard polls the API and the ML readiness proxy every 15 seconds.

For a hosted deployment guide (Render + MongoDB Atlas), see [DEPLOYMENT.md](DEPLOYMENT.md). Runtime model files, cleaned replay data, and generated reports are allowed by `.gitignore` because deployed inference and Model Insights need them; raw data and secrets remain ignored.

To run services individually, use `npm run dev:client`, `npm run dev:server`, or `npm run dev:ml`. The ML command requires the Python dependencies above.

## Health routes

- Express API: <http://127.0.0.1:3001/health>
- FastAPI ML service: <http://127.0.0.1:8000/health>

## Formatting and linting

```bash
npm run lint
npm run format
```

## Prepare the air-quality dataset

Put the city-day CSV at `ml/data/raw/city_day.csv`, then run from the repository root:

```bash
python ml/scripts/prepare_data.py
```

The script writes `ml/data/processed/clean.csv`, `ml/reports/data_summary.json`, `ml/reports/row_audit.csv`, missingness tables, and EDA figures under `ml/reports/eda/`. It parses and sorts by city/date, removes duplicate city/date observations (keeping the first source row), reports missing calendar days, fills no more than three consecutive missing days with prior values from that same city, and leaves longer gaps missing. Its configurable defaults drop pollutant columns with more than 80% missingness and cities with fewer than 30 unique observations. For example:

```bash
python ml/scripts/prepare_data.py --column-missing-threshold 0.75 --city-min-records 60 --top-cities 8
```

The original `AQI_Bucket` labels are checked against the official AQI ranges and then replaced with categories recomputed from AQI. Row audit source numbers refer to CSV line numbers, with the header as line 1. The raw dataset and generated outputs are ignored by Git by default; reports and cleaned data are generated from the CSV placed in the raw data directory.

## Build forecasting features

After preparing the cleaned dataset, run:

```bash
python ml/features.py
```

This writes the next-day supervised feature table to `ml/data/processed/features.csv` and records leakage / online-parity checks in `ml/reports/feature_validation.json`. The table contains date/city metadata, numeric features, and `target_AQI_next_day` / `target_AQI_Bucket_next_day`. Rows without either next-day target are dropped; feature NaNs remain for later train-only imputation.

The online helper is `build_single_row_features(last_14_days, current_day, city_categories=...)` in `ml/features.py`. Since rolling features use `shift(1).rolling(14)`, it needs the 14 calendar days before day t plus the observed row for day t. The helper checks that the dates are consecutive and city-local. Its returned columns match batch features; provide the training city list to keep one-hot columns in the same order at prediction time.

## Evaluate chronological baselines

After generating features, run:

```bash
python ml/baselines.py
```

Rows are assigned by `target_date = Date + 1 day`, so a feature row from December 31 whose label is January 1 belongs to the new year. The defaults are train target dates 2015-2018, validation 2019, and test 2020. The script prints split row counts and bucket balance, defines five expanding-window `TimeSeriesSplit` folds using training dates only, evaluates persistence / 7-day rolling mean / training global mean for regression and majority / persistence for classification, and saves `ml/reports/baselines.json` plus `ml/reports/baselines_table.png`. It flags that the 2020 test period includes COVID lockdown and reports Jan-Feb and Apr-May 2020 separately.

Cut dates and fold count can be changed without editing code, for example:

```bash
python ml/baselines.py --train-start 2015-01-01 --train-end 2018-12-31 --validation-start 2019-01-01 --validation-end 2019-12-31 --test-start 2020-01-01 --test-end 2020-12-31 --cv-splits 5
```

## ML workspace

Offline model training code, notebooks, raw data, reports, and serialized models belong under `/ml`. Dataset files, reports, and generated model artifacts are ignored by Git by default, so a fresh checkout may need to recreate the cleaned data, trained models, and figures before using model-dependent endpoints.

### Full retraining and documentation workflow

Run these commands from the repository root after placing `city_day.csv` under `ml/data/raw/`:

```bash
python ml/scripts/prepare_data.py
python ml/features.py
python ml/baselines.py
python -m ml.train_regression
python -m ml.train_classification
python -m ml.run_experiments
python -m ml.unsupervised
python -m ml.generate_report
```

Each step consumes the preceding saved artifacts. `ml.generate_report` writes `ml/reports/REPORT.md` and `ml/reports/VIVA_QA.md` from saved JSON metrics, summaries, and PNG figures; it does not retrain models or create substitute metrics. To refresh only the documents, run `python -m ml.generate_report` after the desired reports have been generated.
### Train next-day AQI regression models

With `ml/data/processed/features.csv` and `ml/reports/baselines.json` generated, run:

```bash
python -m ml.train_regression
```

This performs seeded `RandomizedSearchCV` with expanding `TimeSeriesSplit` folds on training dates only, selects the winner by validation RMSE by default, then scores candidates once on test for the comparison report. Use `--search-metric MAE` to select by validation MAE, `--n-iter` to change randomized configurations, and `--cv-splits` to change the number of expanding folds. Optional LightGBM is included when installed.

Reports are written under `ml/reports/regression/`; the selected pipeline, feature list, and metadata are saved under `ml/models/`. Test data is not used for tuning or winner selection. If no model beats validation persistence, the command prints the metric gap and validation ranking diagnostics.
### Train next-day AQI bucket classifiers

After generating the feature table and baseline report, run:

```bash
python -m ml.train_classification
```

The script compares weighted and unweighted variants where supported, using balanced sample weights calculated inside each training fold. It tunes against fixed-label macro-F1 with expanding chronological folds, selects by validation macro-F1, and scores the test set after selection. Outputs, including confusion matrices, one-vs-rest curves, per-class and per-city metrics, the learning curve, confident errors, and tree explanation, go to `ml/reports/classification/`. The classifier, feature list, and metadata go to `ml/models/`.
### Validation-based improvement experiments

After Blocks 5 and 6, run:

```bash
python -m ml.run_experiments
```

This compares feature-set sizes, optional Optuna TPE searches, global/per-city/cluster structures, time-aware OOF ensembles, t+2/t+3 forecasts, train-only conformal calibration, weather availability, and validation error slices. Experiment selection uses validation only; the runner opens the test split after final selections and writes the measured outcomes to `ml/reports/experiments.md`, `ml/reports/experiments/`, and final model artifacts under `ml/models/`. Optuna and SHAP are optional dependencies listed in `requirements.txt`; if Optuna is missing, its search is explicitly logged as not run.

### City clusters and anomalous AQI days

With the cleaned dataset available, run:

```bash
python -m ml.unsupervised
```

This profiles each city using pollutant means and standard deviations, monthly seasonal amplitudes, and AQI bucket shares; chooses a K-Means cluster count using the inertia elbow and reports silhouette scores; then fits a per-city Isolation Forest to flag anomalous days. PCA and top-city anomaly plots, cluster descriptions/assignments JSON, and anomaly lists are saved under `ml/reports/unsupervised/`. The Diwali check reports date overlap only and does not imply causation.

### ML service input adapters and predictions

Set `AQI_DATA_SOURCE` in `ml-service/.env` to `manual`, `replay`, or `live` (start by copying `ml-service/.env.example`). In manual mode, use the browser form to paste or upload CSV readings. The input must contain **15 consecutive daily rows**: 14 days before the forecast origin plus the reading for that day. In replay mode, the same form selects a forecast-origin date from the held-out 2020 period and uses only readings up to that date. The live adapter is an unimplemented TODO until a real provider is chosen.

The FastAPI service exposes `GET /cities`, `GET /history?city=Delhi&days=14`, and `POST /predict`. Manual CSV requests use `text/csv` and a `city` query parameter; JSON requests use `{ "city": "Delhi", "readings": [...] }`. Replay requests use `{ "city": "Delhi", "replay_date": "2020-04-30" }`. It returns the AQI forecast, bucket probabilities, the saved 80% conformal interval, model feature importances, and a model artifact hash as the version. Missing trained model/data artifacts prevent predictions and are reported by `/health`.

### Express API, caching, and forecast history

Copy `server/.env.example` to `server/.env`, ensure MongoDB is running, and start the app with `npm run dev`. The Express server proxies prediction requests to the ML service, stores forecasts in MongoDB, and serves only whitelisted report files. In manual mode, submit the same CSV twice to see the second request return `cache: "hit"` and `X-AQORA-Cache: HIT`:

```powershell
curl.exe -X POST "http://127.0.0.1:3001/api/forecast?city=Delhi" -H "Content-Type: text/csv" --data-binary "@readings.csv"
curl.exe -X POST "http://127.0.0.1:3001/api/forecast?city=Delhi" -H "Content-Type: text/csv" --data-binary "@readings.csv"
curl.exe "http://127.0.0.1:3001/api/history?city=Delhi&days=30"
curl.exe "http://127.0.0.1:3001/api/model-info"
curl.exe -o city-clusters.png "http://127.0.0.1:3001/api/reports/unsupervised/city_clusters_pca.png"
```

`GET /api/forecast?city=Delhi` uses the replay adapter and defaults to its latest available held-out forecast origin. Manual input uses `POST /api/forecast` because readings do not belong in a GET query string. Forecast history is saved with a city/date/model/input hash cache key; `/api/history` fills actual AQI and bucket values when the ML reference data has the corresponding target date.

### Rule-based health advice

Forecast responses include `health_advice`, mapped from the predicted bucket using `server/src/config/health-advice-rules.json`. That file holds the AQI thresholds, exercise/window/mask/sensitive-group/indoor-air guidance, disclaimer, and source links. No best-time hint is returned without valid hourly AQI readings. Run `npm test --workspace server` to test all six buckets and the optional hourly hint behavior.

### Browser dashboard

Start the services with `npm run dev`, then open the Vite URL printed by the client (normally `http://127.0.0.1:5173`). The dashboard has Forecast, Trends, Forecast vs actual, and Model Insights views. Forecasts and advice come from `/api/forecast`; trends use `GET /api/trends?city=Delhi&days=30`; saved predictions and matched actuals use `/api/history`. Model Insights loads metrics, split summaries, limitations, and diagnostic figures from `/api/model-info` and the whitelisted `/api/reports/...` artifacts. The client gets adapter configuration and ML readiness through Express (`/api/config` and `/api/ml-health`), so its health badges report the ML service as seen by the API. Initial config/city loading retries with backoff while services start. The trend API accepts `end_date` so replay plots stop at the forecast origin before the next-day point is appended. The views show loading, error, and empty states; chart data is also available in accessible tables or text summaries.
