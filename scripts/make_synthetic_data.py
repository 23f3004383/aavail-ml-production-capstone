#!/usr/bin/env python
"""
Generate synthetic AAVAIL-style invoice data.

The real course data (``cs-train`` / ``cs-production``) is not redistributed in
this repository. This script writes JSON files with the same schema
(one file per month, ``invoices-YYYY-MM.json``) so the whole pipeline can be
run end to end. Drop the real course files into ``data/cs-train`` and
``data/cs-production`` to use them instead; the ingestion code handles both.

Like the real data, some monthly files use the alternative column names
``total_price``, ``StreamID`` and ``TimesViewed``, and some invoice ids carry
letter prefixes, so the ingestion cleaning steps are exercised.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

COUNTRIES = {
    # country: (relative weight, average price)
    "United Kingdom": (0.80, 4.6),
    "EIRE": (0.035, 5.2),
    "Germany": (0.025, 4.1),
    "France": (0.022, 4.3),
    "Norway": (0.015, 5.8),
    "Spain": (0.012, 4.0),
    "Hong Kong": (0.010, 6.1),
    "Portugal": (0.010, 3.9),
    "Singapore": (0.010, 5.5),
    "Netherlands": (0.010, 4.4),
    "Belgium": (0.008, 4.2),
    "Sweden": (0.006, 4.8),
    "Switzerland": (0.005, 5.0),
}


def _daily_invoices(dates, rng, base=28.0, drift=0.0):
    """Expected number of invoices per day: trend + weekly + yearly seasonality."""
    t = np.arange(len(dates))
    doy = dates.dayofyear.values
    weekly = np.where(dates.dayofweek.values == 5, 0.25, 1.0)  # quiet Saturdays
    yearly = 1.0 + 0.45 * np.exp(-((doy - 320) ** 2) / (2 * 25.0 ** 2))  # Nov peak
    trend = 1.0 + 0.0006 * t + drift
    lam = base * weekly * yearly * trend
    return rng.poisson(lam)


def generate(start, end, out_dir, seed, drift=0.0, alt_names_months=(), start_invoice=489000):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    dates = pd.date_range(start, end, freq="D")
    n_inv = _daily_invoices(dates, rng, drift=drift)
    names = list(COUNTRIES)
    weights = np.array([COUNTRIES[c][0] for c in names])
    weights = weights / weights.sum()

    rows = []
    invoice_id = start_invoice
    for day, k in zip(dates, n_inv):
        for _ in range(k):
            invoice_id += 1
            country = names[rng.choice(len(names), p=weights)]
            avg_price = COUNTRIES[country][1] * (1 + drift)
            customer = int(rng.integers(12000, 18300)) if rng.random() > 0.2 else None
            inv = str(invoice_id) if rng.random() > 0.05 else "C" + str(invoice_id)
            for _ in range(int(rng.integers(1, 12))):
                rows.append({
                    "country": country,
                    "customer_id": customer,
                    "day": int(day.day),
                    "invoice": inv,
                    "month": int(day.month),
                    "price": round(float(rng.gamma(2.0, avg_price / 2.0)), 2),
                    "stream_id": "%05d" % int(rng.integers(10000, 14000)),
                    "times_viewed": int(rng.integers(1, 25)),
                    "year": int(day.year),
                })

    df = pd.DataFrame(rows)
    written = []
    for (year, month), month_df in df.groupby(["year", "month"]):
        records = month_df.to_dict(orient="records")
        if (year, month) in alt_names_months:
            for r in records:
                r["total_price"] = r.pop("price")
                r["StreamID"] = r.pop("stream_id")
                r["TimesViewed"] = r.pop("times_viewed")
        for r in records:
            if r["customer_id"] is None or (isinstance(r["customer_id"], float) and np.isnan(r["customer_id"])):
                r["customer_id"] = None
            else:
                r["customer_id"] = float(r["customer_id"])
        path = os.path.join(out_dir, "invoices-%d-%02d.json" % (year, month))
        with open(path, "w") as f:
            json.dump(records, f, separators=(",", ":"))
        written.append(path)
    return df, written, invoice_id


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.path.join(root, "data"))
    args = parser.parse_args()

    train_df, train_files, last_inv = generate(
        "2017-11-28", "2019-07-31", os.path.join(args.data_dir, "cs-train"), seed=42,
        alt_names_months={(2018, 3), (2019, 1)},
    )
    prod_df, prod_files, _ = generate(
        "2019-08-01", "2019-12-31", os.path.join(args.data_dir, "cs-production"), seed=7,
        drift=0.08, alt_names_months={(2019, 9)}, start_invoice=last_inv,
    )
    print("cs-train: %d rows in %d files" % (len(train_df), len(train_files)))
    print("cs-production: %d rows in %d files" % (len(prod_df), len(prod_files)))


if __name__ == "__main__":
    main()
