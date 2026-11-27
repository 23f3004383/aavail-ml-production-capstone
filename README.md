# End-to-End Revenue Forecasting Pipeline & Flask API (AAVAIL Capstone)

Capstone project for the *AI Workflow* course: forecast the revenue AAVAIL will earn in the **next 30 days**, for any of the top 10 countries or for all countries combined, and serve the forecast through a containerised, tested and monitored Flask API.

```
JSON invoices ──► ingestion ──► daily time series ──► features ──► model comparison
 (data/cs-*)      (scripts/      (11 series: "all"      (look-back    (baseline, linear,
                  ingestion.py)   + top 10 countries)    windows)      RF, gradient boosting)
                                                                            │
         monitoring ◄── logs ◄── Flask API (/train /predict /logs) ◄── best model per country
   (scripts/monitoring.py)       (app/api.py, Docker)                  (models/sl-*.joblib)
```

## Peer-review checklist

| Rubric question | Where to find it |
|---|---|
| Unit tests for the API | [`tests/test_api.py`](tests/test_api.py): 9 tests using Flask's test client |
| Unit tests for the model | [`tests/test_model.py`](tests/test_model.py): ingestion, comparison, train, load, predict |
| Unit tests for the logging | [`tests/test_logging.py`](tests/test_logging.py): train and predict logs |
| All tests run with one script and pass | `python tests/run_all_tests.py` runs 29 tests, all passing (also run during `docker build`) |
| Mechanism to monitor performance | [`scripts/monitoring.py`](scripts/monitoring.py) and the `/monitor` endpoint: production RMSE vs. training RMSE, IsolationForest and Wasserstein drift checks, log summary |
| Read/write tests isolated from production models and logs | Tests use temporary `AAVAIL_MODEL_DIR` / `AAVAIL_LOG_DIR` directories, a `test` model prefix and `test-*.log` files; each test suite asserts that `models/` and `logs/` are unchanged ([`tests/isolation.py`](tests/isolation.py)) |
| API predicts for one country and for all countries | `/predict?country=united_kingdom&...` and `/predict?country=all&...` (see [API usage](#api-usage)) |
| Data ingestion is a function/script for automation | [`scripts/ingestion.py`](scripts/ingestion.py): `fetch_data`, `convert_to_ts`, `fetch_ts`, `engineer_features`, plus a CLI |
| Multiple models compared | Baseline, linear regression, random forest and gradient boosting, for every country ([`scripts/train_models.py`](scripts/train_models.py), [`notebooks/02_model_comparison.ipynb`](notebooks/02_model_comparison.ipynb)) |
| EDA uses visualisations | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb): 7 charts |
| Everything in a working Docker image | [`Dockerfile`](Dockerfile): installs, ingests, trains, runs all tests, serves the API |
| Visualisation comparing model to baseline | [`reports/baseline_vs_model.png`](reports/baseline_vs_model.png), [`reports/model_comparison.png`](reports/model_comparison.png), and notebook 02 |

## Repository structure

```
aavail-ml-production-capstone/
├── README.md
├── Dockerfile                  # ingest + train + test at build time, serve API with gunicorn
├── requirements.txt            # pinned runtime dependencies
├── requirements-dev.txt        # + notebook tooling
├── data/
│   ├── cs-train/               # monthly invoice JSON files (training)
│   └── cs-production/          # monthly invoice JSON files (production / monitoring)
├── scripts/
│   ├── config.py               # all paths, overridable with environment variables
│   ├── ingestion.py            # automated ingestion and feature engineering
│   ├── baseline.py             # naive baseline model
│   ├── train_models.py         # model comparison, training, loading, prediction, figures
│   ├── monitoring.py           # performance and drift monitoring
│   └── make_synthetic_data.py  # generates the sample data
├── app/
│   ├── api.py                  # Flask API
│   └── logger.py               # train/predict logging
├── models/                     # saved production models (sl-<country>-0_1.joblib)
├── logs/                       # production logs (created at run time)
├── reports/                    # comparison figures and monitoring report
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_comparison.ipynb
└── tests/
    ├── run_all_tests.py        # single test runner
    ├── isolation.py            # temporary dirs for models/logs during tests
    ├── test_api.py
    ├── test_model.py
    ├── test_logging.py
    └── test_monitoring.py
```

## About the data

The files in `data/` are **synthetic**, produced by `scripts/make_synthetic_data.py`. They have the same schema as the course data (one `invoices-YYYY-MM.json` per month), including the course data's messier parts: some months use `total_price` / `StreamID` / `TimesViewed` column names, and some invoice ids have letter prefixes. To use the course data, replace the JSON files in `data/cs-train` and `data/cs-production`, then retrain. No code changes are needed.

The production data (Aug–Dec 2019) was generated with ~8% higher prices and includes the November peak, so the monitoring step has real drift to detect.

## Quick start

### With Docker

```bash
docker build -t aavail-capstone .
docker run -p 8080:8080 aavail-capstone
```

The build ingests the data, trains the production models and runs the whole test suite. If any test fails, the build fails.

### Without Docker

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt

python scripts/ingestion.py --clean      # build the daily time series
python scripts/train_models.py           # compare models, train one per country, save figures
python tests/run_all_tests.py            # run all unit tests
python scripts/monitoring.py             # performance + drift report -> reports/
python -m app.api                        # API on http://localhost:8080
```

## API usage

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | health check |
| POST | `/train` | retrain; body `{"mode": "prod"}` or `{"mode": "test"}` |
| GET / POST | `/predict` | 30-day revenue forecast |
| GET | `/logs` | list log files |
| GET | `/logs/<filename>` | download a log file |
| GET | `/monitor` | prediction and training counts from the logs |

**All countries combined**

```bash
curl -X POST http://localhost:8080/predict \
     -H "Content-Type: application/json" \
     -d '{"query": {"country": "all", "year": 2018, "month": 1, "day": 5}}'
```

```json
{"country": "all", "model_name": "gradient_boosting", "target_date": "2018-01-05",
 "y_pred": [21882.58], "description": "forecast revenue for the 30 days starting at target_date"}
```

**A single country** (`united_kingdom`, `eire`, `germany`, `france`, `norway`, `hong_kong`, `singapore`, `spain`, `netherlands`, `portugal`; "United Kingdom" also works)

```bash
curl "http://localhost:8080/predict?country=united_kingdom&year=2019&month=3&day=1"
```

An unknown country, a date outside the data range or missing fields return HTTP 400 with an error message.

## EDA highlights

See [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

* The United Kingdom accounts for most of the revenue, so each of the top 10 countries gets its own model, plus one for all countries.
* Revenue trends upwards, peaks every November and dips every Saturday.
* Daily revenue is strongly correlated with invoices and views.
* Features: revenue in the previous 7/14/28/70 days, revenue in the same 30-day window a year earlier, and 30-day averages of invoices and views. Target: revenue over the next 30 days.

## Model comparison

Hold-out set: the last 20% of days, in time order. Grid search uses `TimeSeriesSplit` cross-validation.

All countries combined:

| model | RMSE | MAE | MAPE |
|---|---:|---:|---:|
| **gradient_boosting** | **899** | 752 | 2.7% |
| random_forest | 904 | 717 | 2.6% |
| baseline (naive) | 1038 | 832 | 3.0% |
| linear_regression | 1857 | 1541 | 5.6% |

![Model comparison](reports/model_comparison.png)

![Best model vs baseline](reports/baseline_vs_model.png)

Gradient boosting improves RMSE by about 13% over the naive baseline for all countries combined. For the small countries the data is noisy, and linear regression or the baseline often wins. `train_models.py` therefore picks the best model **per country**: the per-country table is in notebook 02.

## Monitoring

`python scripts/monitoring.py` writes `reports/monitoring_report.json`, `monitoring_performance.csv` and `monitoring_performance.png`:

1. **Performance:** RMSE on the production period divided by the hold-out RMSE from training. A ratio above 1.5 flags the country for retraining.
2. **Drift:** an IsolationForest flags outlying feature rows, and Wasserstein distances between training and production feature/target distributions are compared with thresholds bootstrapped from the training data.
3. **Usage:** prediction and training counts from the logs (also available at `/monitor`).

![Monitoring](reports/monitoring_performance.png)

On the sample production data, the drift check detects the price increase and the November peak (feature and target drift). The tree models for `all` and `united_kingdom` cannot extrapolate above the revenue seen in training, so they are flagged for retraining. This is the situation the monitoring step is meant to catch.

## Logging

Every training run and every prediction is appended to a monthly CSV log in `logs/`:

* `train-YYYY-MM.log`: id, timestamp, country, chosen model, training period, hold-out RMSE, runtime, model version
* `predict-YYYY-MM.log`: id, timestamp, country, target date, prediction, runtime, model version

## Testing and isolation

```bash
python tests/run_all_tests.py
```

29 tests: API (9), model and ingestion (12), logging (6), monitoring (2). For isolation from production:

* every suite sets `AAVAIL_MODEL_DIR`, `AAVAIL_LOG_DIR` and `AAVAIL_REPORT_DIR` to a fresh temporary directory, which is deleted afterwards;
* training and prediction run in `test` mode: models are saved as `test-*.joblib` and logs as `test-*.log`;
* each suite takes a snapshot of `models/` and `logs/` before it runs and asserts that nothing changed.
