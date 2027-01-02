# MemFlow containers

The backend container is a Linux CPU-only runtime. It uses Python 3.11 slim,
the official PyTorch CPU wheel index, and a non-root `memflow` user (UID 10001).
The multi-stage build leaves build tooling and model weights out of the runtime
image. Uvicorn runs one worker by default so each process does not duplicate
model weights. The service binds `0.0.0.0` and listens on `PORT` (default 7860,
also the default Docker Spaces app port). The container liveness probe checks
`/health/live`; `/health/ready` separately reports whether a local model has
been registered. Docker Spaces use port 7860 by default, and this image uses
the same port. ([Spaces port reference](https://huggingface.co/docs/hub/spaces-config-reference),
[PyTorch CPU installation](https://pytorch.org/get-started/previous-versions/))

Model files are not in the image. `/models`, the Hugging Face cache, the Torch
cache, and temporary files are separate writable locations. The image defaults
to `MEMFLOW_MODEL_DIR=/models`, `HF_HOME=/data/huggingface`,
`TORCH_HOME=/data/torch`, and `TMPDIR=/tmp/memflow`.

## Build and run the backend

```bash
docker build -t memflow-api:local .
docker run --rm --name memflow-api \
  -p 7860:7860 \
  -v memflow-models:/models \
  -v memflow-hf-cache:/data/huggingface \
  -v memflow-torch-cache:/data/torch \
  memflow-api:local
```

Without a local model, liveness is healthy and readiness returns 503. To fetch
the fixed approved GPT-2 checkpoint at startup, explicitly opt in:

```bash
docker run --rm --name memflow-api \
  -p 7860:7860 \
  -e MEMFLOW_DOWNLOAD_MODEL_IDS=gpt2 \
  -e MEMFLOW_GPT2_REVISION=main \
  -v memflow-models:/models \
  -v memflow-hf-cache:/data/huggingface \
  memflow-api:local
```

`MEMFLOW_DOWNLOAD_MODEL_IDS` accepts only the built-in `gpt2` identifier and
maps it to `openai-community/gpt2`. Set `MEMFLOW_GPT2_REVISION` to a reviewed
commit SHA for repeatable deployment. A private Hugging Face token can be
passed as the runtime-only `HF_TOKEN` environment variable; it is not baked into
the image. Public API requests cannot invoke the downloader and model loading
remains local-files-only.

Check the live container and logs:

```bash
docker ps
docker inspect --format '{{.State.Health.Status}}' memflow-api
docker logs -f memflow-api
curl -i http://localhost:7860/health/live
curl -i http://localhost:7860/health/ready
```

Stop cleanly with `docker stop memflow-api`. Uvicorn is PID 1 through `exec`,
receives SIGTERM, and runs the FastAPI lifespan cleanup. The stop grace period
is 30 seconds by default (`MEMFLOW_SHUTDOWN_TIMEOUT_SECONDS`); Compose allows
40 seconds before forceful termination.

## Local frontend and backend Compose

```bash
docker compose up --build
```

Open `http://localhost:5173`. The backend is at `http://localhost:7860`. To
download the approved model on startup, prefix the command with
`MEMFLOW_DOWNLOAD_MODEL_IDS=gpt2`. The frontend runs Vite in a Node container;
the backend remains the production Linux image. Change host ports with
`MEMFLOW_API_PORT` and `MEMFLOW_FRONTEND_PORT`. Stop with `docker compose down`.
Named model and dependency cache volumes persist; `docker compose down -v`
removes them too.

## Hugging Face Spaces

Configure a Docker Space with `app_port: 7860` in the Space README YAML. Set
`PORT=7860` (the image default), and set `MEMFLOW_DOWNLOAD_MODEL_IDS=gpt2` if
the checkpoint should be downloaded into Space storage at container start.
Enable persistent Space storage or an external mounted volume if model files
must survive rebuilds. This project does not include a Spaces configuration
file, account, or deployment.

## Troubleshooting and limits

- **Docker daemon unavailable:** start Docker Desktop or the configured Linux
  daemon, then check `docker info` before building.
- **Readiness is 503:** no complete approved GPT-2 safetensors checkpoint is
  present in `/models`; configure the startup download ID or mount a local
  checkpoint directory.
- **Download failure:** verify outbound Hub access, writable model/cache
  volumes, the selected revision, and `HF_TOKEN` only if the repository needs
  authentication. The downloader rejects IDs outside its allowlist.
- **Permission denied on bind mounts:** the process runs as UID/GID 10001. Give
  that identity read access to mounted checkpoints and write access to cache,
  download, and temporary directories.
- **Model memory pressure:** CPU-only PyTorch does not provide a process RSS
  limit. Managed memory and admission estimates do not cap model-load peaks,
  temporary tensors, or native allocator overhead. Apply host/container memory
  limits appropriate to the selected checkpoint.
- One worker is intentional. Increasing workers duplicates model and cache
  state; the entrypoint keeps one worker. GPU/CUDA and Apple MPS are not part of
  this image.
