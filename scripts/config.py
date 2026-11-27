"""
Central path configuration.

Every path is read from an environment variable on each call, so tests (and
the Docker image) can point models, logs and data at other directories without
touching production files.

    AAVAIL_DATA_DIR    training data (default: data/cs-train)
    AAVAIL_PROD_DIR    production data (default: data/cs-production)
    AAVAIL_MODEL_DIR   saved models (default: models/)
    AAVAIL_LOG_DIR     train/predict logs (default: logs/)
    AAVAIL_REPORT_DIR  figures and reports (default: reports/)
"""

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_VERSION = 0.1
MODEL_VERSION_NOTE = "per-country model selected from baseline, linear, random forest and gradient boosting"


def _path(env_name, default):
    path = os.environ.get(env_name, default)
    return os.path.abspath(path)


def data_dir():
    return _path("AAVAIL_DATA_DIR", os.path.join(ROOT_DIR, "data", "cs-train"))


def prod_dir():
    return _path("AAVAIL_PROD_DIR", os.path.join(ROOT_DIR, "data", "cs-production"))


def model_dir():
    return _path("AAVAIL_MODEL_DIR", os.path.join(ROOT_DIR, "models"))


def log_dir():
    return _path("AAVAIL_LOG_DIR", os.path.join(ROOT_DIR, "logs"))


def report_dir():
    return _path("AAVAIL_REPORT_DIR", os.path.join(ROOT_DIR, "reports"))
