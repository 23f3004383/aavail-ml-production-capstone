#!/usr/bin/env python
"""
Performance monitoring.

Three checks, all written to reports/monitoring_report.json:

1. Model performance on production data - the saved models predict every
   day of the production period (data/cs-production) whose 30-day target is
   complete, and the RMSE is compared with the hold-out RMSE from training.
   A ratio above ``DEGRADATION_THRESHOLD`` flags the country for retraining.

2. Data drift - an IsolationForest (outliers) and Wasserstein distances
   (feature and target distribution shift) fitted on training data are used
   to score the production data. Thresholds come from bootstrap samples of
   the training data itself.

3. Log summary - number of predictions and models trained, read from the
   prediction and training logs.

    python scripts/monitoring.py
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import config  # noqa: E402
from scripts.ingestion import convert_to_ts, country_key, engineer_features, fetch_data  # noqa: E402
from scripts.train_models import PROD_PREFIX, metrics, model_load  # noqa: E402

DEGRADATION_THRESHOLD = 1.5


def get_monitoring_tools(X, y, n_bootstrap=200, seed=0):
    """Fit outlier and distribution-shift detectors on training data."""
    rng = np.random.default_rng(seed)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    iso = IsolationForest(contamination=0.05, random_state=seed).fit(X_scaled)

    x_dist, y_dist = [], []
    for _ in range(n_bootstrap):
        idx = rng.choice(len(y), size=max(10, len(y) // 5), replace=True)
        x_dist.append(np.mean([wasserstein_distance(X_scaled[:, j], X_scaled[idx, j])
                               for j in range(X_scaled.shape[1])]))
        y_dist.append(wasserstein_distance(y, y[idx]))
    return {
        "scaler": scaler, "isolation_forest": iso, "X_scaled": X_scaled, "y": np.asarray(y),
        "wasserstein_X_threshold": float(np.percentile(x_dist, 97.5)),
        "wasserstein_y_threshold": float(np.percentile(y_dist, 97.5)),
    }


def check_drift(X_new, y_new, tools):
    """Score new data against the training data. Returns a dict of results."""
    X_new_scaled = tools["scaler"].transform(X_new)
    outlier_rate = float(np.mean(tools["isolation_forest"].predict(X_new_scaled) == -1))
    w_x = float(np.mean([wasserstein_distance(tools["X_scaled"][:, j], X_new_scaled[:, j])
                         for j in range(X_new_scaled.shape[1])]))
    w_y = float(wasserstein_distance(tools["y"], y_new))
    return {
        "outlier_rate": outlier_rate,
        "wasserstein_X": w_x, "wasserstein_X_threshold": tools["wasserstein_X_threshold"],
        "wasserstein_y": w_y, "wasserstein_y_threshold": tools["wasserstein_y_threshold"],
        "feature_drift": w_x > tools["wasserstein_X_threshold"],
        "target_drift": w_y > tools["wasserstein_y_threshold"],
    }


def production_features(train_dir, prod_dir):
    """
    Features and targets for each country on production dates. Training and
    production invoices are combined so the look-back features of early
    production days are complete.
    """
    train_df, prod_df = fetch_data(train_dir), fetch_data(prod_dir)
    prod_start = np.datetime64(prod_df["invoice_date"].min().normalize(), "D")
    df = pd.concat([train_df, prod_df], ignore_index=True)
    countries = {"all": None}
    countries.update({country_key(c): c for c in df["country"].unique()})

    out = {}
    for key, name in countries.items():
        X, y, dates = engineer_features(convert_to_ts(df, country=name), training=True)
        keep = dates >= prod_start
        if keep.any():
            out[key] = {"X": X[keep].reset_index(drop=True), "y": y[keep], "dates": dates[keep]}
    return out


def evaluate_performance(train_dir=None, prod_dir=None, prefix=PROD_PREFIX):
    """Compare production RMSE with training hold-out RMSE for each model."""
    train_dir, prod_dir = train_dir or config.data_dir(), prod_dir or config.prod_dir()
    train_data, models = model_load(prefix=prefix, data_dir=train_dir, training=True)
    prod_data = production_features(train_dir, prod_dir)

    rows, drift = [], {}
    for country, saved in sorted(models.items()):
        if country not in prod_data:
            continue
        p = prod_data[country]
        m = metrics(p["y"], saved["model"].predict(p["X"]))
        ratio = m["rmse"] / saved["holdout_rmse"] if saved["holdout_rmse"] else np.nan
        rows.append({"country": country, "model_name": saved["model_name"],
                     "train_holdout_rmse": saved["holdout_rmse"], "production_rmse": m["rmse"],
                     "production_mape": m["mape"], "rmse_ratio": ratio,
                     "needs_retraining": bool(ratio > DEGRADATION_THRESHOLD)})
        tools = get_monitoring_tools(train_data[country]["X"], train_data[country]["y"])
        drift[country] = check_drift(p["X"], p["y"], tools)
    return pd.DataFrame(rows), drift


def summarize_logs(log_dir=None, include_test=False):
    """Count training and prediction events in the logs."""
    log_dir = log_dir or config.log_dir()
    summary = {"predictions": 0, "trainings": 0, "predictions_by_country": {}}
    if not os.path.isdir(log_dir):
        return summary
    for name in sorted(os.listdir(log_dir)):
        if not name.endswith(".log") or (name.startswith("test-") and not include_test):
            continue
        df = pd.read_csv(os.path.join(log_dir, name))
        if "predict-" in name:
            summary["predictions"] += len(df)
            for country, n in df["country"].value_counts().items():
                summary["predictions_by_country"][country] = summary["predictions_by_country"].get(country, 0) + int(n)
        elif "train-" in name:
            summary["trainings"] += len(df)
    return summary


def plot_performance(perf, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    perf = perf.sort_values("rmse_ratio")
    colors = ["#e76f51" if r else "#2a9d8f" for r in perf["needs_retraining"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(perf["country"], perf["rmse_ratio"], color=colors)
    ax.axvline(1.0, color="black", lw=1)
    ax.axvline(DEGRADATION_THRESHOLD, color="#e76f51", ls="--", label="retrain threshold")
    ax.set_xlabel("Production RMSE / training hold-out RMSE")
    ax.set_title("Model performance on production data")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_monitoring(train_dir=None, prod_dir=None, out_dir=None, prefix=PROD_PREFIX):
    out_dir = out_dir or config.report_dir()
    os.makedirs(out_dir, exist_ok=True)
    perf, drift = evaluate_performance(train_dir, prod_dir, prefix=prefix)
    report = {"performance": perf.to_dict(orient="records"), "drift": drift,
              "logs": summarize_logs(), "degradation_threshold": DEGRADATION_THRESHOLD}
    with open(os.path.join(out_dir, "monitoring_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    perf.to_csv(os.path.join(out_dir, "monitoring_performance.csv"), index=False)
    plot_performance(perf, os.path.join(out_dir, "monitoring_performance.png"))
    return report


def main():
    parser = argparse.ArgumentParser(description="Monitor model performance and data drift.")
    parser.add_argument("--train-dir", default=None)
    parser.add_argument("--prod-dir", default=None)
    args = parser.parse_args()
    report = run_monitoring(args.train_dir, args.prod_dir)
    perf = pd.DataFrame(report["performance"])
    print(perf.to_string(index=False, float_format="%.2f"))
    print("\ndrift (all countries):", json.dumps(report["drift"].get("all"), indent=2, default=float))
    print("logs:", report["logs"])


if __name__ == "__main__":
    main()
