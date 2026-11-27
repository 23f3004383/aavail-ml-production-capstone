"""
Logging for model training and prediction.

Each event is appended as a CSV row to a monthly log file:

    logs/train-YYYY-MM.log      one row per trained model
    logs/predict-YYYY-MM.log    one row per prediction

When ``test=True`` the file names get a ``test-`` prefix, so unit tests never
write into the production logs. The log directory itself can also be moved
with the ``AAVAIL_LOG_DIR`` environment variable (see scripts/config.py).
"""

import csv
import os
import time
import uuid
from datetime import date

from scripts import config

TRAIN_HEADER = ["unique_id", "timestamp", "country", "model_name", "period",
                "eval_test", "runtime", "model_version", "model_version_note"]
PREDICT_HEADER = ["unique_id", "timestamp", "country", "target_date",
                  "y_pred", "y_proba", "runtime", "model_version"]


def _log_path(kind, test=False):
    today = date.today()
    prefix = "test-" if test else ""
    name = "%s%s-%d-%02d.log" % (prefix, kind, today.year, today.month)
    return os.path.join(config.log_dir(), name)


def _append(path, header, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(row)
    return path


def _runtime(seconds):
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return "%03d:%02d:%02d" % (h, m, s)


def update_train_log(country, model_name, period, eval_test, runtime,
                     model_version, model_version_note, test=False):
    """Append one training event and return the log file path."""
    row = [uuid.uuid4(), time.time(), country, model_name, str(period),
           str(eval_test), _runtime(runtime), model_version, model_version_note]
    return _append(_log_path("train", test), TRAIN_HEADER, row)


def update_predict_log(country, y_pred, y_proba, target_date, runtime,
                       model_version, test=False):
    """Append one prediction event and return the log file path."""
    row = [uuid.uuid4(), time.time(), country, target_date,
           list(map(float, y_pred)), y_proba, _runtime(runtime), model_version]
    return _append(_log_path("predict", test), PREDICT_HEADER, row)


def list_logs():
    folder = config.log_dir()
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.endswith(".log"))
