#!/usr/bin/env python
"""
Model comparison, training, loading and prediction.

For every country (the top 10 by revenue, plus "all"), four candidates are
compared on a chronological hold-out set (the last 20% of days):

    baseline           naive forecast: revenue of the previous 28 days * 30/28
    linear_regression  scaled linear regression
    random_forest      random forest, small grid search
    gradient_boosting  gradient boosting, small grid search

The candidate with the lowest hold-out RMSE is refit on all of the country's
data and saved to ``models/``. With ``test=True`` the models get the ``test``
prefix (production models use ``sl``) and use smaller grids, so the unit
tests never overwrite production models.

    python scripts/train_models.py            # train production models + figures
    python scripts/train_models.py --test     # quick test-mode training
"""

import argparse
import os
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import config  # noqa: E402
from scripts.baseline import NaiveBaseline  # noqa: E402
from scripts.ingestion import engineer_features, fetch_ts  # noqa: E402
from app.logger import update_predict_log, update_train_log  # noqa: E402

PROD_PREFIX = "sl"
TEST_PREFIX = "test"
TEST_COUNTRIES = ("all", "united_kingdom")


def candidate_models(test=False):
    """Name -> (estimator, param grid)."""
    n_trees = [20] if test else [50, 100]
    depth = [None] if test else [None, 6]
    return {
        "baseline": (NaiveBaseline(), None),
        "linear_regression": (
            Pipeline([("scale", StandardScaler()), ("reg", LinearRegression())]), None),
        "random_forest": (
            Pipeline([("scale", StandardScaler()),
                      ("reg", RandomForestRegressor(random_state=42))]),
            {"reg__n_estimators": n_trees, "reg__max_depth": depth}),
        "gradient_boosting": (
            Pipeline([("scale", StandardScaler()),
                      ("reg", GradientBoostingRegressor(random_state=42))]),
            {"reg__n_estimators": n_trees, "reg__learning_rate": [0.05, 0.1]}),
    }


def _fit(estimator, grid, X, y):
    if grid is None:
        return estimator.fit(X, y)
    search = GridSearchCV(estimator, grid, cv=TimeSeriesSplit(n_splits=3),
                          scoring="neg_root_mean_squared_error", n_jobs=-1)
    search.fit(X, y)
    return search.best_estimator_


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    nonzero = y_true != 0
    mape = np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100 if nonzero.any() else np.nan
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "mape": float(mape)}


def compare_models(ts, test=False, holdout=0.2):
    """
    Fit every candidate on the first 80% of days, score on the last 20%.

    Returns (scores DataFrame sorted by RMSE, fitted models, hold-out data).
    """
    X, y, dates = engineer_features(ts)
    split = int(len(y) * (1 - holdout))
    X_train, X_test, y_train, y_test = X.iloc[:split], X.iloc[split:], y[:split], y[split:]

    rows, fitted = [], {}
    for name, (estimator, grid) in candidate_models(test).items():
        model = _fit(estimator, grid, X_train, y_train)
        fitted[name] = model
        rows.append({"model": name, **metrics(y_test, model.predict(X_test))})
    scores = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    holdout_data = {"X": X_test, "y": y_test, "dates": dates[split:]}
    return scores, fitted, holdout_data


def _model_path(prefix, country):
    version = re.sub(r"\.", "_", str(config.MODEL_VERSION))
    return os.path.join(config.model_dir(), "%s-%s-%s.joblib" % (prefix, country, version))


def _train_one(ts, country, test=False):
    t0 = time.time()
    scores, _, _ = compare_models(ts, test=test)
    best = scores.iloc[0]
    estimator, grid = candidate_models(test)[best["model"]]
    X, y, dates = engineer_features(ts)
    model = _fit(estimator, grid, X, y)  # refit on all data

    prefix = TEST_PREFIX if test else PROD_PREFIX
    os.makedirs(config.model_dir(), exist_ok=True)
    path = _model_path(prefix, country)
    joblib.dump({"model": model, "model_name": best["model"], "country": country,
                 "holdout_rmse": float(best["rmse"]), "scores": scores,
                 "version": config.MODEL_VERSION}, path)

    period = "%s:%s" % (str(dates[0]), str(dates[-1]))
    update_train_log(country, best["model"], period, {"rmse": round(float(best["rmse"]), 2)},
                     time.time() - t0, config.MODEL_VERSION, config.MODEL_VERSION_NOTE, test=test)
    return path, scores


def model_train(data_dir=None, test=False, countries=None, verbose=False):
    """Train one model per country. Returns {country: comparison scores}."""
    data_dir = data_dir or config.data_dir()
    ts_data = fetch_ts(data_dir)
    if countries is None:
        countries = TEST_COUNTRIES if test else list(ts_data)
    results = {}
    for country in countries:
        if country not in ts_data:
            raise ValueError("no data for country '%s'" % country)
        path, scores = _train_one(ts_data[country], country, test=test)
        results[country] = scores
        if verbose:
            best = scores.iloc[0]
            print("%-16s best=%-18s rmse=%10.2f -> %s" % (country, best["model"], best["rmse"],
                                                           os.path.basename(path)))
    return results


def model_load(prefix=PROD_PREFIX, data_dir=None, training=False):
    """
    Load the saved models with the given prefix, plus the features needed to
    predict on any date in ``data_dir``. Returns (all_data, all_models).
    """
    folder = config.model_dir()
    files = [f for f in os.listdir(folder)
             if f.startswith(prefix + "-") and f.endswith(".joblib")] if os.path.isdir(folder) else []
    if not files:
        raise FileNotFoundError("no '%s' models found in %s - train first" % (prefix, folder))

    all_models = {}
    for f in files:
        saved = joblib.load(os.path.join(folder, f))
        all_models[saved["country"]] = saved

    ts_data = fetch_ts(data_dir or config.data_dir())
    all_data = {}
    for country, ts in ts_data.items():
        X, y, dates = engineer_features(ts, training=training)
        all_data[country] = {"X": X, "y": y, "dates": np.array([str(d) for d in dates])}
    return all_data, all_models


def model_predict(country, year, month, day, all_models=None, all_data=None, test=False):
    """Predict revenue for the 30 days starting at year-month-day."""
    t0 = time.time()
    if all_models is None or all_data is None:
        all_data, all_models = model_load(prefix=TEST_PREFIX if test else PROD_PREFIX)

    country = re.sub(r"\s+", "_", str(country).strip().lower())
    if country not in all_models:
        raise ValueError("no model for country '%s'; available: %s" % (country, sorted(all_models)))
    if country not in all_data:
        raise ValueError("no data for country '%s'" % country)

    try:
        target_date = "%04d-%02d-%02d" % (int(year), int(month), int(day))
    except (TypeError, ValueError):
        raise ValueError("year, month and day must be integers")

    data = all_data[country]
    if target_date not in data["dates"]:
        raise ValueError("date %s not in range %s to %s" % (target_date, data["dates"][0], data["dates"][-1]))

    idx = int(np.where(data["dates"] == target_date)[0][0])
    query = data["X"].iloc[[idx]]
    y_pred = all_models[country]["model"].predict(query)

    update_predict_log(country, y_pred, None, target_date, time.time() - t0,
                       config.MODEL_VERSION, test=test)
    return {"y_pred": y_pred, "y_proba": None,
            "model_name": all_models[country]["model_name"], "target_date": target_date}


def save_comparison_figures(country="all", data_dir=None, out_dir=None):
    """Write the model comparison table and baseline-vs-model plots to reports/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = out_dir or config.report_dir()
    os.makedirs(out_dir, exist_ok=True)
    ts = fetch_ts(data_dir or config.data_dir())[country]
    scores, fitted, hold = compare_models(ts)
    scores.to_csv(os.path.join(out_dir, "model_comparison_%s.csv" % country), index=False)

    colors = ["#2a9d8f" if m == scores.iloc[0]["model"] else ("#e76f51" if m == "baseline" else "#8d99ae")
              for m in scores["model"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(scores["model"], scores["rmse"], color=colors)
    for i, v in enumerate(scores["rmse"]):
        ax.text(v, i, "  %.0f" % v, va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Hold-out RMSE (30-day revenue)")
    ax.set_title("Model comparison - %s (lower is better)" % country)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "model_comparison.png"), dpi=120)
    plt.close(fig)

    best = scores.iloc[0]["model"]
    dates = pd.to_datetime(hold["dates"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(dates, hold["y"], color="black", lw=2, label="actual")
    ax.plot(dates, fitted["baseline"].predict(hold["X"]), color="#e76f51", ls="--",
            label="baseline (RMSE %.0f)" % scores.set_index("model").loc["baseline", "rmse"])
    ax.plot(dates, fitted[best].predict(hold["X"]), color="#2a9d8f",
            label="%s (RMSE %.0f)" % (best, scores.iloc[0]["rmse"]))
    ax.set_ylabel("Revenue over next 30 days")
    ax.set_title("Best model vs. baseline on hold-out period - %s" % country)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "baseline_vs_model.png"), dpi=120)
    plt.close(fig)
    return scores


def main():
    parser = argparse.ArgumentParser(description="Compare models and train one per country.")
    parser.add_argument("--test", action="store_true", help="quick training with the 'test' prefix")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    model_train(args.data_dir, test=args.test, verbose=True)
    if not args.test and not args.no_figures:
        print(save_comparison_figures(data_dir=args.data_dir).to_string(index=False))
    print("done in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
