"""
Flask API for the AAVAIL revenue forecast.

Endpoints
---------
GET  /                       health check and endpoint list
POST /train                  train models   body: {"mode": "test" | "prod"}
GET  /predict                ?country=all&year=2018&month=1&day=5[&mode=test]
POST /predict                body: {"query": {"country": "all", "year": 2018,
                                              "month": 1, "day": 5}, "mode": "prod"}
GET  /logs                   list log files
GET  /logs/<filename>        download a log file
GET  /monitor                prediction/training counts from the logs

Run locally:   python -m app.api        (port 8080)
"""

import os

from flask import Flask, abort, jsonify, request, send_from_directory

from app.logger import list_logs
from scripts import config
from scripts.monitoring import summarize_logs
from scripts.train_models import PROD_PREFIX, TEST_PREFIX, model_load, model_predict, model_train

app = Flask(__name__)
_cache = {}


def _is_test(mode):
    return str(mode).lower() == "test"


def _load(test):
    """Load models once per mode and keep them in memory."""
    key = (TEST_PREFIX if test else PROD_PREFIX, config.model_dir(), config.data_dir())
    if key not in _cache:
        _cache[key] = model_load(prefix=key[0], data_dir=key[2])
    return _cache[key]


@app.route("/", methods=["GET"])
def index():
    return jsonify({"service": "aavail-revenue-forecast", "status": "ok",
                    "model_version": config.MODEL_VERSION,
                    "endpoints": ["/train", "/predict", "/logs", "/logs/<filename>", "/monitor"]})


@app.route("/train", methods=["POST"])
def train():
    body = request.get_json(silent=True) or {}
    test = _is_test(body.get("mode", "prod"))
    results = model_train(config.data_dir(), test=test)
    _cache.clear()
    return jsonify({"status": "trained", "mode": "test" if test else "prod",
                    "models": {c: s.iloc[0]["model"] for c, s in results.items()}})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        body = request.get_json(silent=True)
        if not body or "query" not in body:
            return jsonify({"error": "request body must be JSON with a 'query' object"}), 400
        query, mode = body["query"], body.get("mode", "prod")
    else:
        query, mode = request.args, request.args.get("mode", "prod")

    missing = [k for k in ("country", "year", "month", "day") if k not in query]
    if missing:
        return jsonify({"error": "missing query fields: %s" % ", ".join(missing)}), 400

    test = _is_test(mode)
    try:
        all_data, all_models = _load(test)
        result = model_predict(query["country"], query["year"], query["month"], query["day"],
                               all_models=all_models, all_data=all_data, test=test)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"country": str(query["country"]), "target_date": result["target_date"],
                    "model_name": result["model_name"],
                    "y_pred": [float(v) for v in result["y_pred"]],
                    "description": "forecast revenue for the 30 days starting at target_date"})


@app.route("/logs", methods=["GET"])
def logs_index():
    return jsonify({"logs": list_logs()})


@app.route("/logs/<filename>", methods=["GET"])
def logs(filename):
    if not filename.endswith(".log") or filename not in list_logs():
        abort(404)
    return send_from_directory(config.log_dir(), filename, mimetype="text/csv")


@app.route("/monitor", methods=["GET"])
def monitor():
    include_test = _is_test(request.args.get("mode", "prod"))
    return jsonify(summarize_logs(include_test=include_test))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=False)
