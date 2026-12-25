# MLflow — image allégée dédiée (pas de code applicatif ni torch).
# Construction : docker compose build mlflow
FROM python:3.11-slim

ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m pip install --upgrade pip && \
    python -m pip install mlflow==3.18.0

EXPOSE 5000

ENTRYPOINT ["python", "-m", "mlflow", "server", \
            "--backend-store-uri", "sqlite:////mlruns/mlflow.db", \
            "--artifacts-destination", "/mlruns/artifacts", \
            "--host", "0.0.0.0", "--port", "5000"]
