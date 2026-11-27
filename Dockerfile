# AAVAIL revenue forecast: ingestion, model training, monitoring and Flask API
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8080

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/ scripts/
COPY app/ app/
COPY tests/ tests/
COPY data/ data/

# Ingest the data, train the production models and run the unit tests at
# build time, so a broken pipeline fails the build.
RUN python scripts/ingestion.py --clean \
 && python scripts/train_models.py --no-figures \
 && python tests/run_all_tests.py

EXPOSE 8080
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 2 --timeout 300 app.api:app"]
