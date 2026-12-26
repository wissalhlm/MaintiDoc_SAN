# Image applicative MaintiDoc — bot Telegram.
# Construction : docker compose --profile telegram build telegram
FROM python:3.11-slim

ENV PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    PIPER_MODEL=/app/models/piper/fr_FR-tom-medium.onnx

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install -r requirements-docker.txt

RUN mkdir -p /app/models/piper && \
    python -c "from urllib.request import urlretrieve; base='https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/tom/medium/fr_FR-tom-medium'; urlretrieve(base+'.onnx', '/app/models/piper/fr_FR-tom-medium.onnx'); urlretrieve(base+'.onnx.json', '/app/models/piper/fr_FR-tom-medium.onnx.json')"

COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY data ./data
COPY assets/avatar ./assets/avatar
COPY gradio_app.py ./

ENTRYPOINT ["python", "-m", "src.telegram.bot"]
