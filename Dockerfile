FROM ghcr.io/astral-sh/uv:0.14.0 AS uv
FROM python:3.12-slim-trixie AS base
# Triton needs a C compiler at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates espeak-ng gcc libc6-dev libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM base AS builder
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git
COPY pyproject.toml uv.lock ./
RUN CMAKE_BUILD_PARALLEL_LEVEL=4 \
    CMAKE_ARGS="-DGGML_NATIVE=OFF" \
    UV_HTTP_TIMEOUT=300 \
    uv sync --frozen --extra inference --no-dev --no-cache

FROM base
LABEL org.opencontainers.image.source=https://github.com/piiq/voxtream-server
COPY --from=builder /app/.venv /app/.venv
COPY LICENSE ./
COPY voxtream_server/ voxtream_server/
ENV PATH="/app/.venv/bin:$PATH" \
    TRITON_PTXAS_PATH=/app/.venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas \
    USER=voxtream \
    HOME=/data \
    XDG_CACHE_HOME=/data \
    NLTK_DATA=/data/nltk_data \
    TORCHINDUCTOR_CACHE_DIR=/data/torchinductor \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DOWNLOAD_TIMEOUT=180 \
    HF_HUB_ETAG_TIMEOUT=3 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN mkdir -p /data/nltk_data && chown -R 10001:10001 /data
USER 10001:10001
RUN python -c "from voxtream.generator import SpeechGenerator"
EXPOSE 8792
HEALTHCHECK --start-period=10m --interval=30s --timeout=5s \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8792/healthz', timeout=3)"
CMD ["uvicorn", "voxtream_server.app:app", "--host", "0.0.0.0", "--port", "8792", "--no-access-log"]
