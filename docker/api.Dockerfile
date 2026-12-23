# Image applicative MaintiDoc — API FastAPI.
# Construction : docker compose build api
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements-docker.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install -r requirements-docker.txt

COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY data ./data
COPY gradio_app.py ./

EXPOSE 8000

# Provisionne les comptes bcrypt (idempotent) puis démarre l'API.
ENTRYPOINT ["/bin/sh", "-c", "python scripts/init_auth.py && exec uvicorn src.api.app:app --host 0.0.0.0 --port 8000"]
