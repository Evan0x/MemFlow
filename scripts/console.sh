#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${project_dir}/.venv/bin/python"
if [[ ! -x "${python_bin}" ]]; then
  echo "Install Python dependencies first: python3 -m venv .venv && .venv/bin/python -m pip install -e '.[api,gpt2]'" >&2
  exit 1
fi
if [[ ! -d "${project_dir}/frontend/node_modules" ]]; then
  echo "Install frontend dependencies first: cd frontend && npm ci" >&2
  exit 1
fi

api_port="${MEMFLOW_API_PORT:-8000}"
frontend_port="${MEMFLOW_FRONTEND_PORT:-5173}"
if [[ ! "${api_port}" =~ ^[0-9]+$ || ! "${frontend_port}" =~ ^[0-9]+$ ]]; then
  echo "MEMFLOW_API_PORT and MEMFLOW_FRONTEND_PORT must be numeric." >&2
  exit 1
fi

cleanup() {
  if [[ -n "${api_pid:-}" ]]; then
    kill "${api_pid}" 2>/dev/null || true
    wait "${api_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "${project_dir}"
"${python_bin}" -m uvicorn memflow.api.app:app --host 127.0.0.1 --port "${api_port}" &
api_pid=$!
export VITE_MEMFLOW_API_URL="http://127.0.0.1:${api_port}"
echo "MemFlow Console: http://127.0.0.1:${frontend_port}"
cd frontend
npm run dev -- --host 127.0.0.1 --port "${frontend_port}" --strictPort
