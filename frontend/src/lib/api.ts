import type { BenchmarksResponse, ConfigCapabilitiesResponse, ConfigResponse, ConfigUpdate, EngineResponse, ExecutionResponse, InferenceStart, ModelsResponse, RequestListResponse, SessionResponse, StatusResponse, SystemResponse, TelemetryResponse } from '../types/api'

const BASE_URL = (import.meta.env.VITE_MEMFLOW_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, { headers: { 'Content-Type': 'application/json' }, ...init })
  if (!response.ok) throw new Error(`${response.status}: ${await response.text()}`)
  return response.json() as Promise<T>
}

export const api = {
  baseUrl: BASE_URL,
  health: () => request<StatusResponse>('/api/health'),
  system: () => request<SystemResponse>('/api/system'),
  models: () => request<ModelsResponse>('/api/models'),
  config: () => request<ConfigResponse>('/api/config'),
  configCapabilities: () => request<ConfigCapabilitiesResponse>('/api/config/capabilities'),
  updateConfig: (body: ConfigUpdate) => request<ConfigResponse>('/api/config', { method: 'POST', body: JSON.stringify(body) }),
  metrics: () => request<TelemetryResponse>('/api/metrics'),
  memory: () => request<TelemetryResponse>('/api/memory'),
  execution: () => request<ExecutionResponse>('/api/execution'),
  engine: () => request<EngineResponse>('/api/engine'),
  benchmarks: () => request<BenchmarksResponse>('/api/benchmarks'),
  startInference: (body: InferenceStart) => request<StatusResponse>('/api/inference/start', { method: 'POST', body: JSON.stringify(body) }),
  stopInference: () => request<StatusResponse>('/api/inference/stop', { method: 'POST' }),
  inferenceSession: () => request<SessionResponse>('/api/inference/session'),
  requests: () => request<RequestListResponse>('/api/requests'),
  cancelRequest: (requestId: string) => request<{ timestamp: number; request: unknown; cancellation_requested: boolean }>(`/api/requests/${encodeURIComponent(requestId)}/cancel`, { method: 'POST' }),
  metricsSocket: () => `${BASE_URL.replace(/^http/, 'ws')}/ws/metrics`,
}
