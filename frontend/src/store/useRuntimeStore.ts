import { create } from 'zustand'
import { api } from '../lib/api'
import type { ConfigResponse, ExecutionResponse, ModelsResponse, StatusResponse, SystemResponse, TelemetryResponse } from '../types/api'

type Connection = 'connected' | 'disconnected' | 'checking'
interface RuntimeState {
  connection: Connection; error: string | null; health: StatusResponse | null; system: SystemResponse | null
  models: ModelsResponse | null; config: ConfigResponse | null; telemetry: TelemetryResponse | null
  execution: ExecutionResponse | null; history: Array<{ time: number; rss: number; managed: number }>
  refresh: () => Promise<void>; applyTelemetry: (telemetry: TelemetryResponse) => void; startInference: (prompt: string, maxNewTokens: number) => Promise<void>; stopInference: () => Promise<void>
  updateConfig: (config: Record<string, unknown>) => Promise<void>
}

export const useRuntimeStore = create<RuntimeState>((set, get) => ({
  connection: 'checking', error: null, health: null, system: null, models: null, config: null, telemetry: null, execution: null, history: [],
  refresh: async () => {
    try {
      const [health, system, models, config, telemetry, execution] = await Promise.all([api.health(), api.system(), api.models(), api.config(), api.metrics(), api.execution()])
      const rss = telemetry.metrics.process_rss?.value
      const managed = telemetry.metrics.managed_cache?.value
      set({ health, system, models, config, telemetry, execution, connection: 'connected', error: null })
      get().applyTelemetry(telemetry)
    } catch (error) { set({ connection: 'disconnected', error: error instanceof Error ? error.message : 'Backend unavailable' }) }
  },
  applyTelemetry: (telemetry) => {
    const previous = get().telemetry
    if (previous && telemetry.timestamp - previous.timestamp < 0.5) return
    const rss = telemetry.metrics.process_rss?.value
    const managed = telemetry.metrics.managed_cache?.value
    set({ telemetry, history: rss != null && managed != null ? [...get().history.slice(-119), { time: telemetry.timestamp, rss, managed }] : get().history, execution: get().execution ? { ...get().execution!, events: telemetry.events || get().execution!.events } : get().execution })
  },
  startInference: async (prompt, maxNewTokens) => { await api.startInference({ prompt, max_new_tokens: maxNewTokens }); await get().refresh() },
  stopInference: async () => { await api.stopInference(); await get().refresh() },
  updateConfig: async (config) => { const response = await api.updateConfig(config); set({ config: response }) },
}))
