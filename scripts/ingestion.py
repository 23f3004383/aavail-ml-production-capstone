#!/usr/bin/env python
"""
Automated data ingestion for the AAVAIL revenue data.

Pipeline:
    fetch_data(data_dir)        -> one clean DataFrame from all monthly JSON files
    convert_to_ts(df, country)  -> daily time series (revenue, invoices, views...)
    fetch_ts(data_dir)          -> time series for the top 10 countries + "all",
                                   cached as CSV in <data_dir>/ts-data
    engineer_features(ts)       -> model matrix X, target y (revenue over the
                                   next 30 days) and the matching dates

Run it from the command line to (re)build the cached time series:

    python scripts/ingestion.py --data-dir data/cs-train --clean
"""

import argparse
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import config  # noqa: E402

COLUMNS = ["country", "customer_id", "day", "invoice", "month",
           "price", "stream_id", "times_viewed", "year"]
RENAME = {"total_price": "price", "StreamID": "stream_id", "TimesViewed": "times_viewed"}
TOP_N_COUNTRIES = 10


def country_key(country):
    """'United Kingdom' -> 'united_kingdom'."""
    return re.sub(r"\s+", "_", country.strip().lower())


def fetch_data(data_dir):
    """Load and clean every ``*.json`` invoice file in ``data_dir``."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError("data directory does not exist: %s" % data_dir)
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".json"))
    if not files:
        raise FileNotFoundError("no .json files found in %s" % data_dir)

    frames = []
    for name in files:
        df = pd.read_json(os.path.join(data_dir, name), dtype={"invoice": str, "stream_id": str})
        df = df.rename(columns=RENAME)
        missing = set(COLUMNS) - set(df.columns)
        if missing:
            raise ValueError("%s is missing columns: %s" % (name, sorted(missing)))
        frames.append(df[COLUMNS])

    df = pd.concat(frames, ignore_index=True)
    # invoice ids sometimes carry letters (e.g. "C489449"); keep the number only
    df["invoice"] = df["invoice"].astype(str).str.replace(r"\D+", "", regex=True)
    df["stream_id"] = df["stream_id"].astype(str)
    df["invoice_date"] = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=df["day"]), errors="coerce")
    df = df.dropna(subset=["invoice_date"])
    df = df[df["price"] >= 0]
    df = df.sort_values("invoice_date").reset_index(drop=True)
    return df


def convert_to_ts(df, country=None):
    """Aggregate invoice lines into one row per day (missing days filled with 0)."""
    start = df["invoice_date"].min().normalize()
    stop = df["invoice_date"].max().normalize()
    days = pd.date_range(start, stop, freq="D")

    if country is not None:
        if country not in set(df["country"]):
            raise ValueError("country not found: %s" % country)
        df = df[df["country"] == country]

    grouped = df.groupby(df["invoice_date"].dt.normalize())
    ts = pd.DataFrame({
        "purchases": grouped.size(),
        "unique_invoices": grouped["invoice"].nunique(),
        "unique_streams": grouped["stream_id"].nunique(),
        "total_views": grouped["times_viewed"].sum(),
        "revenue": grouped["price"].sum(),
    }).reindex(days, fill_value=0)
    ts.index.name = "date"
    ts = ts.reset_index()
    ts["year_month"] = ts["date"].dt.strftime("%Y-%m")
    return ts


def top_countries(df, n=TOP_N_COUNTRIES):
    return df.groupby("country")["price"].sum().sort_values(ascending=False).index[:n].tolist()


def fetch_ts(data_dir, clean=False, ts_dir=None, verbose=False):
    """
    Return ``{country_key: daily time series}`` for 'all' plus the top 10
    countries by revenue. Results are cached as CSV files in ``ts_dir``
    (default ``<data_dir>/ts-data``); ``clean=True`` rebuilds the cache.
    """
    ts_dir = ts_dir or os.path.join(data_dir, "ts-data")
    if clean and os.path.isdir(ts_dir):
        for f in os.listdir(ts_dir):
            if f.endswith(".csv"):
                os.remove(os.path.join(ts_dir, f))

    cached = sorted(f for f in os.listdir(ts_dir) if f.endswith(".csv")) if os.path.isdir(ts_dir) else []
    if cached:
        if verbose:
            print("... loading cached time series from %s" % ts_dir)
        return {f[3:-4]: pd.read_csv(os.path.join(ts_dir, f), parse_dates=["date"]) for f in cached}

    t0 = time.time()
    df = fetch_data(data_dir)
    result = {"all": convert_to_ts(df)}
    for country in top_countries(df):
        result[country_key(country)] = convert_to_ts(df, country=country)

    os.makedirs(ts_dir, exist_ok=True)
    for key, ts in result.items():
        ts.to_csv(os.path.join(ts_dir, "ts-%s.csv" % key), index=False)
    if verbose:
        print("... built %d time series in %.1fs -> %s" % (len(result), time.time() - t0, ts_dir))
    return result


def engineer_features(ts, training=True):
    """
    Build features for each day from the history before it, and the target:
    total revenue over the following 30 days.

    With ``training=True`` the last 30 days are dropped, because their
    target window is incomplete.
    """
    dates = ts["date"].values.astype("datetime64[D]")
    revenue = ts["revenue"].values.astype(float)
    invoices = ts["unique_invoices"].values.astype(float)
    views = ts["total_views"].values.astype(float)

    features = defaultdict(list)
    y = np.zeros(dates.size)
    for i, day in enumerate(dates):
        for num in (7, 14, 28, 70):
            mask = (dates >= day - np.timedelta64(num, "D")) & (dates < day)
            features["previous_%d" % num].append(revenue[mask].sum())

        mask = (dates >= day) & (dates < day + np.timedelta64(30, "D"))
        y[i] = revenue[mask].sum()

        mask = (dates >= day - np.timedelta64(365, "D")) & (dates < day - np.timedelta64(335, "D"))
        features["previous_year"].append(revenue[mask].sum())

        mask = (dates >= day - np.timedelta64(30, "D")) & (dates < day)
        features["recent_invoices"].append(invoices[mask].mean() if mask.any() else 0.0)
        features["recent_views"].append(views[mask].mean() if mask.any() else 0.0)

    X = pd.DataFrame(features).fillna(0)
    if training:
        keep = dates <= dates.max() - np.timedelta64(30, "D")
        X, y, dates = X[keep].reset_index(drop=True), y[keep], dates[keep]
    return X, y, dates


def main():
    parser = argparse.ArgumentParser(description="Ingest AAVAIL invoice data into daily time series.")
    parser.add_argument("--data-dir", default=config.data_dir())
    parser.add_argument("--clean", action="store_true", help="rebuild the cached time series")
    args = parser.parse_args()
    ts = fetch_ts(args.data_dir, clean=args.clean, verbose=True)
    for key, df in ts.items():
        print("%-16s %4d days  revenue=%12.2f" % (key, len(df), df["revenue"].sum()))


if __name__ == "__main__":
    main()
