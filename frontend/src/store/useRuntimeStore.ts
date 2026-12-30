import { create } from 'zustand'
import { api } from '../lib/api'
import type { ConfigResponse, ExecutionResponse, InferenceSession, InferenceStart, ModelsResponse, StatusResponse, SystemResponse, TelemetryResponse } from '../types/api'

type Connection = 'connected' | 'disconnected' | 'checking'
interface RuntimeState {
  connection: Connection; error: string | null; health: StatusResponse | null; system: SystemResponse | null
  models: ModelsResponse | null; config: ConfigResponse | null; telemetry: TelemetryResponse | null
  session: InferenceSession | null; startPending: boolean
  execution: ExecutionResponse | null; history: Array<{ time: number; rss: number; managed: number }>
  refresh: () => Promise<void>; applyTelemetry: (telemetry: TelemetryResponse) => void; applySession: (session: InferenceSession | null) => void
  startInference: (request: InferenceStart) => Promise<StatusResponse>; stopInference: () => Promise<void>
  updateConfig: (config: Record<string, unknown>) => Promise<void>
}

export const useRuntimeStore = create<RuntimeState>((set, get) => ({
  connection: 'checking', error: null, health: null, system: null, models: null, config: null, telemetry: null, execution: null, session: null, startPending: false, history: [],
  refresh: async () => {
    try {
      const [health, system, models, config, telemetry, execution, session] = await Promise.all([api.health(), api.system(), api.models(), api.config(), api.metrics(), api.execution(), api.inferenceSession()])
      set({ health, system, models, config, execution, connection: 'connected', error: null })
      get().applyTelemetry(telemetry)
      get().applySession(session.session)
    } catch (error) { set({ connection: 'disconnected', error: error instanceof Error ? error.message : 'Backend unavailable' }) }
  },
  applyTelemetry: (telemetry) => {
    const previous = get().telemetry
    if (previous && telemetry.timestamp - previous.timestamp < 0.5) return
    const rss = telemetry.metrics.process_rss?.value
    const managed = telemetry.metrics.managed_cache?.value
    set({ telemetry, history: rss != null && managed != null ? [...get().history.slice(-119), { time: telemetry.timestamp, rss, managed }] : get().history, execution: get().execution ? { ...get().execution!, events: telemetry.events || get().execution!.events } : get().execution })
  },
  applySession: (session) => {
    if (!session) return
    const current = get().session
    if (current?.session_id !== session.session_id || session.updated_at >= current.updated_at) set({ session })
  },
  startInference: async (request) => {
    if (get().startPending || ['running', 'cancelling'].includes(get().health?.status || '')) throw new Error('A generation session is already active.')
    set({ startPending: true })
    try {
      const response = await api.startInference(request)
      set({ session: null, health: response })
      await get().refresh()
      return response
    } finally { set({ startPending: false }) }
  },
  stopInference: async () => {
    const response = await api.stopInference()
    set({ health: response, session: get().session ? { ...get().session!, status: response.status } : null })
    await get().refresh()
  },
  updateConfig: async (config) => { const response = await api.updateConfig(config); set({ config: response }) },
}))
