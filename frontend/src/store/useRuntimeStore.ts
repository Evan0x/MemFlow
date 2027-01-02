import { create } from 'zustand'
import { api } from '../lib/api'
import type { ConfigResponse, EngineResponse, ExecutionResponse, InferenceSession, InferenceStart, ModelsResponse, StatusResponse, SystemResponse, TelemetryResponse } from '../types/api'

type Connection = 'connected' | 'disconnected' | 'checking'
type Stream = 'connecting' | 'connected' | 'disconnected'
export interface RuntimeState {
  connection: Connection; stream: Stream; error: string | null; health: StatusResponse | null; system: SystemResponse | null
  models: ModelsResponse | null; config: ConfigResponse | null; telemetry: TelemetryResponse | null
  session: InferenceSession | null; startPending: boolean; engine: EngineResponse | null
  execution: ExecutionResponse | null; history: Array<{ time: number; rss: number; managed: number | null }>
  refresh: () => Promise<void>; poll: () => Promise<void>; applyTelemetry: (telemetry: TelemetryResponse) => void; applySession: (session: InferenceSession | null) => void
  startInference: (request: InferenceStart) => Promise<StatusResponse>; stopInference: () => Promise<void>
  updateConfig: (config: Record<string, unknown>) => Promise<void>
}

let refreshPending = false
let pollPending = false

const liveRuntimeStore = create<RuntimeState>((set, get) => ({
  connection: 'checking', stream: 'connecting', error: null, health: null, system: null, models: null, config: null, telemetry: null, execution: null, session: null, startPending: false, engine: null, history: [],
  refresh: async () => {
    if (refreshPending) return
    refreshPending = true
    try {
      const [health, system, models, config, telemetry, execution, session, engine] = await Promise.all([api.health(), api.system(), api.models(), api.config(), api.metrics(), api.execution(), api.inferenceSession(), api.engine()])
      set({ health, system, models, config, execution, engine, connection: 'connected', error: null })
      get().applyTelemetry(telemetry)
      get().applySession(session.session)
    } catch (error) { set({ connection: 'disconnected', error: error instanceof Error ? error.message : 'Backend unavailable' }) }
    finally { refreshPending = false }
  },
  poll: async () => {
    if (pollPending) return
    pollPending = true
    try {
      const streamAvailable = get().stream === 'connected'
      const [health, execution, session, telemetry, engine] = await Promise.all([
        api.health(), api.execution(),
        streamAvailable ? Promise.resolve(null) : api.inferenceSession(),
        streamAvailable ? Promise.resolve(null) : api.metrics(),
        api.engine(),
      ])
      const wasDisconnected = get().connection !== 'connected'
      set({ health, execution, engine, connection: 'connected', error: null })
      if (session) get().applySession(session.session)
      if (telemetry) get().applyTelemetry(telemetry)
      if (wasDisconnected) void get().refresh()
    } catch (error) { set({ connection: 'disconnected', error: error instanceof Error ? error.message : 'Backend unavailable' }) }
    finally { pollPending = false }
  },
  applyTelemetry: (telemetry) => {
    const previous = get().telemetry
    if (previous && telemetry.timestamp < previous.timestamp) return
    const rss = telemetry.metrics.process_rss?.value
    const managed = telemetry.metrics.managed_cache?.value
    const history = get().history
    const append = rss != null && (!history.length || telemetry.timestamp - history[history.length - 1].time >= 1)
    const execution = get().execution
    const events = execution && telemetry.events?.length
      ? [...new Map([...execution.events, ...telemetry.events].map(event => [String(event.id), event])).values()].slice(-256)
      : execution?.events
    set({ telemetry, history: append ? [...history.slice(-119), { time: telemetry.timestamp, rss, managed: managed ?? null }] : history,
      execution: execution ? { ...execution, events: events || [] } : null })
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

// The live store remains the sole destination for backend responses. The hook
// only projects an independently loaded recording while Demo Mode is selected.
// This keeps replay data out of WebSocket/API state and vice versa.
import { useDemoStore } from './useDemoStore'
type RuntimeSelector<T> = (state: RuntimeState) => T
type RuntimeHook = {
  <T = RuntimeState>(selector?: RuntimeSelector<T>): T
  getState: typeof liveRuntimeStore.getState
  setState: typeof liveRuntimeStore.setState
  subscribe: typeof liveRuntimeStore.subscribe
}
export const useRuntimeStore: RuntimeHook = Object.assign(
  <T = RuntimeState>(selector?: RuntimeSelector<T>) => {
    const select = selector || ((state: RuntimeState) => state as unknown as T)
    const live = liveRuntimeStore(select)
    const demo = useDemoStore(state => state.mode === 'demo')
    const snapshot = useDemoStore(state => state.snapshot)
    return demo ? select({ ...liveRuntimeStore.getState(), ...snapshot }) : live
  },
  { getState: liveRuntimeStore.getState, setState: liveRuntimeStore.setState, subscribe: liveRuntimeStore.subscribe },
)
