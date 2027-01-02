# Vercel frontend deployment

MemFlow Console is a static React/Vite application. Its recordings and the v0.3.0 benchmark bundle are served from `frontend/public/demo/`; Demo Mode does not need FastAPI, model files, or any environment variables.

## Vercel project settings

Import `Evan0x/MemFlow` into Vercel and set these project build settings:

| Setting | Value |
| --- | --- |
| Framework Preset | Vite |
| Root Directory | `frontend` |
| Install Command | `npm ci` |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Node.js Version | `22.x` (Vite requires Node 20.19+ or 22.12+) |

`frontend/vercel.json` checks in the framework, install/build/output settings, SPA fallback, security headers, and immutable caching for hashed `/assets/` files. Keep Vercel's Root Directory set to `frontend` so this config and `frontend/package-lock.json` are used. No backend, Vercel Function, database, or paid service is required for the static demo.

## Environment variables

All variables are optional for a Demo Mode only deployment. Add them in **Project → Settings → Environment Variables**, select Production and Preview as needed, and redeploy after changes because Vite embeds `VITE_*` values in the built assets.

| Variable | Example | Purpose |
| --- | --- | --- |
| `VITE_MEMFLOW_API_URL` | `https://api.example.com` | FastAPI origin for Live Mode. Set it to HTTPS in a public HTTPS deployment. Do not include `/api` at the end. |
| `VITE_MEMFLOW_WS_URL` | `wss://api.example.com/ws/metrics` | Optional explicit WebSocket URL. If omitted, the frontend derives `/ws/metrics` from the API URL and changes HTTPS to WSS. |
When the API URL is unset in a production build, Live Mode reports that no backend is configured and makes no same-origin or localhost connection attempt. Local Vite development retains its same-origin fallback, and `scripts/console.sh` continues to supply the configured local API URL.

For Live Mode, configure the FastAPI CORS allowlist with the exact Vercel origin, including the scheme (for example `https://memflow.example.com`). Enable secure cookies on the backend when serving HTTPS. A same-site frontend/API pairing, such as `console.example.com` and `api.example.com`, is the most compatible choice for the existing strict request-owner cookie. Cross-site API hosts may have browser cookie restrictions. Vercel hosts only the frontend; deploy the backend separately on infrastructure you operate.

## Local production build

From the repository root:

```sh
cd frontend
npm ci
npm run build
npm run preview -- --host 127.0.0.1
```

The static output is `frontend/dist/`. Use a direct URL such as `/serving` to confirm the SPA rewrite on Vercel; the checked-in rewrite maps unknown routes to `index.html`, while Vercel serves existing static assets directly.

The frontend already lazy-loads the serving, policy, playground, benchmark, and execution graph routes. Their chunks are requested when the corresponding page is visited. The recorded benchmark bundle is loaded only on the Benchmarks page, and the selected replay file is fetched independently from the small scenario catalog.

For current Vercel setting behavior, see [Configure a Build](https://vercel.com/docs/builds/configure-a-build), [Static Configuration with `vercel.json`](https://vercel.com/docs/project-configuration/vercel-json), and [Rewrites](https://vercel.com/docs/routing/rewrites). Vite's Node version requirement is in the [Vite guide](https://vite.dev/guide/).
