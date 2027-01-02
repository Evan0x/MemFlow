# syntax=docker/dockerfile:1

FROM python:3.11-slim-bookworm AS builder

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m venv "$VIRTUAL_ENV"

# Official CPU wheel index keeps CUDA runtime libraries out of this image.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0"

WORKDIR /build
COPY pyproject.toml README.md ./
COPY memflow ./memflow

# Transformers 4 and Pydantic 2 match the supported adapter/schema APIs.
RUN pip install \
      "numpy" "psutil" "safetensors" \
      "fastapi>=0.110" "uvicorn>=0.29" "websockets>=12" "pydantic>=2.6,<3" \
      "transformers>=4.40,<5" "huggingface-hub>=0.20" \
    && pip install --no-deps .

FROM python:3.11-slim-bookworm AS runtime

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/memflow \
    HF_HOME=/data/huggingface \
    HF_HUB_CACHE=/data/huggingface/hub \
    TORCH_HOME=/data/torch \
    TMPDIR=/tmp/memflow \
    MEMFLOW_MODEL_DIR=/models \
    PORT=7860

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 memflow \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/memflow --shell /usr/sbin/nologin memflow \
    && mkdir -p /models /data/huggingface /data/torch /tmp/memflow \
    && chown -R 10001:10001 /home/memflow /models /data /tmp/memflow

COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 scripts/docker-entrypoint.sh /usr/local/bin/memflow-entrypoint
RUN chmod 0555 /usr/local/bin/memflow-entrypoint

USER 10001:10001
WORKDIR /home/memflow

EXPOSE 7860
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/health/live',timeout=4)" || exit 1

ENTRYPOINT ["/usr/local/bin/memflow-entrypoint"]
