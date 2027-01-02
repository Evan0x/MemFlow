# Security and deployment readiness

MemFlow remains a local inference project. The HTTP hardening below narrows
exposure, but it does not make the current single-process inference runtime a
hardened multi-tenant production service.

## Environment configuration

Copy `.env.example` to `.env` and explicitly load it before running the backend:

```bash
set -a
source .env
set +a
.venv/bin/python -m uvicorn memflow.api.app:app --host "$MEMFLOW_API_HOST" --port "$MEMFLOW_API_PORT"
```

Use `frontend/.env.example` for `VITE_MEMFLOW_API_URL`; leave it empty for a
same-origin deployment. The console launcher sets the local API URL and an
exact CORS origin automatically. Never commit `.env` files or put an API key in
frontend variables. `MEMFLOW_API_KEY` is an optional bearer key for `/v1/*`. Public demo mode
sets its anonymous owner cookie `Secure` by default; set
`MEMFLOW_COOKIE_SECURE=false` only for local HTTP smoke checks.

`MEMFLOW_CORS_ORIGINS` is a comma-separated exact origin allowlist. It has no
wildcard or localhost regex. WebSocket origins are checked against the same
allowlist. Configure only the frontend origin and use TLS for non-local access.

## Guardrails

`PUBLIC_DEMO_MODE=true` applies conservative defaults and hard ceilings:

- Up to 120 requests per configured rate window; the default is 30 per minute.
- Up to 16,000 prompt characters and 4,096 prompt tokens.
- Up to 512 generated tokens, batch size 4, four active requests, and 16 queued requests.
- A 120 second request timeout by default and a 1 GiB global managed-memory
  quota ceiling.
- Exact approved model IDs from `MEMFLOW_APPROVED_MODEL_IDS`; no discovered model outside that list is exposed.
- Prefix cache disabled, admin/configuration writes rejected, global request IDs and path/session detail suppressed.
- Anonymous request records are scoped to an unguessable HttpOnly SameSite cookie. Other owners receive 404 for request detail and cancellation.

The limits can be lowered with the corresponding `MEMFLOW_*` variables. Demo
mode enforces ceilings for the resource counts above. Local development mode
keeps the existing controls and model discovery behavior. API request schemas
reject unknown fields. Prompts and stop sequences are bounded; server-provided
model IDs resolve only to validated local GPT-2 checkpoints. Loading uses
`local_files_only=True`.

HTTP logs contain method, route, status, and elapsed time only. Prompt, output,
request body, authorization header, and cookies are not logged. The in-memory
rate limiter uses the direct peer IP; configure a trusted proxy explicitly if
needed, and do not assume forwarded headers are validated. Demo request
ownership and rate history are process-local and reset when the process exits.

## Health and shutdown

`GET /health/live` reports process liveness. `GET /health/ready` returns 200
only if the API lifecycle is active and at least one approved local model is
registered; it does not warm-load model weights. Shutdown signals active
requests, drains the request manager, stops the executor, and unloads idle
model instances.

## Manual smoke commands

These checks do not require a checkpoint or external service. Run the API with
`PUBLIC_DEMO_MODE=true`, `MEMFLOW_COOKIE_SECURE=false` for local HTTP, a
non-empty exact CORS origin, and the optional rate limit set low for the 429
check:

```bash
curl -i http://127.0.0.1:8000/health/live
curl -i http://127.0.0.1:8000/health/ready
curl -i -c /tmp/memflow-cookies http://127.0.0.1:8000/api/requests
curl -i -b /tmp/memflow-cookies -X POST http://127.0.0.1:8000/api/config \
  -H 'Content-Type: application/json' -d '{"budget_bytes":1024}'
curl -i -b /tmp/memflow-cookies -X POST http://127.0.0.1:8000/api/request-scheduling \
  -H 'Content-Type: application/json' -d '{"policy":"fifo"}'
curl -i http://127.0.0.1:8000/api/models
curl -i http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"../../etc/passwd","prompt":"hello"}'
curl -i -X OPTIONS http://127.0.0.1:8000/api/models \
  -H 'Origin: https://not-allowed.example' -H 'Access-Control-Request-Method: GET'
```

Expected: liveness 200; readiness 200 only when a local approved checkpoint is
present; admin writes 403; arbitrary model ID 404; disallowed CORS origin gets
no `Access-Control-Allow-Origin`. For request privacy, submit two requests with
separate cookie jars against a local model, then verify each jar sees only its
own IDs and receives 404 for the other request ID. Check cancellation by
cancelling one active and one queued ID and confirming terminal state and
released model active-request count. Graceful shutdown can be checked by
sending SIGTERM during one active request and confirming the process exits after
cooperative cleanup.

## Deployment blockers and known limitations

- No TLS termination, identity provider, tenant accounts, persistent sessions,
  distributed rate limiter, or cross-worker request ownership is included.
- Cookie ownership is anonymous and in-memory; it protects accidental cross-user
  reads in a single process but is not an account system. Use HTTPS, one worker,
  and a trusted ingress for an internet demo.
- Rate limits key on direct peer IP and are bypassable if clients can rotate
  source addresses. There is no trusted-proxy configuration in this release.
- Managed-memory quotas and admission estimates do not cap process RSS, model
  load peak, native allocator fragmentation, or temporary PyTorch allocations.
  Do not expose the service to untrusted workloads without OS/container memory
  and CPU limits.
- Continuous batching and cancellation are cooperative at model execution
  boundaries; an in-progress native forward pass cannot be interrupted safely.
- Chat completion remains unsupported for base GPT-2. Only locally available
  validated GPT-2 checkpoints are served. No arbitrary architecture adapter or
  public model download is available.
- The local console still has global operational views in unrestricted local
  mode; public demo mode suppresses per-request details and admin writes.
- `npm audit` on the checked-in frontend lockfile reported zero advisories in
  this audit; `pip-audit` was unavailable, so Python dependency advisories remain
  unverified. Python dependency constraints are ranges, not a lockfile. Pin and
  scan the resolved environment for a deployment. The API extra explicitly
  requires Pydantic 2 because the schemas use its validators.
