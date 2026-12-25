# Image applicative MaintiDoc — serveur MCP (streamable-http).
# Construction : docker compose build mcp
FROM python:3.11-slim

ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10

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

ENTRYPOINT ["python", "src/mcp/server.py", "--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8000"]
