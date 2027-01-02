import { create } from 'zustand'
import type { RuntimeState } from './useRuntimeStore'

export interface DemoScenario {
  id: string
  title: string
  description: string
  concepts: string[]
  available: boolean
  unavailable_reason?: string
  file?: string
  sample_count?: number
  duration_seconds?: number
  metadata?: { recorded_at?: string; model?: string; hardware?: Record<string, unknown>; configuration?: Record<string, unknown> }
}
interface Recording {
  schema: 'memflow.recording'
  schema_version: 1
  scenario_id: string
  metadata: DemoScenario['metadata']
  shared?: { execution_plan?: import('../types/api').ExecutionPlan | null }
  samples: Array<Partial<RuntimeState> & { timestamp: number }>
}
interface DemoState {
  mode: 'demo' | 'live'
  scenarios: DemoScenario[]
  scenarioId: string
  snapshot: Partial<RuntimeState>
  recording: Recording | null
  sampleIndex: number
  playing: boolean
  speed: number
  catalogLoading: boolean
  catalogError: string
  recordingError: string
  setMode: (mode: 'demo' | 'live') => void
  loadCatalog: () => Promise<void>
  selectScenario: (id: string) => Promise<void>
  setIndex: (index: number) => void
  setPlaying: (playing: boolean) => void
  setSpeed: (speed: number) => void
  advance: () => void
}

const offlineSnapshot: Partial<RuntimeState> = { connection: 'connected', stream: 'disconnected', error: null, health: null,
  system: null, models: null, config: null, telemetry: null, session: null, startPending: false, engine: null, execution: null, history: [],
  refresh: async () => {}, poll: async () => {}, applyTelemetry: () => {}, applySession: () => {},
  startInference: async () => { throw new Error('Inference is disabled during recorded playback.') },
  stopInference: async () => {}, updateConfig: async () => { throw new Error('Configuration changes are disabled during recorded playback.') } }

const updateAt = (recording: Recording | null, index: number) => {
  if (!recording?.samples.length) return { sampleIndex: 0, snapshot: offlineSnapshot }
  const safeIndex = Math.max(0, Math.min(index, recording.samples.length - 1))
  const sample = recording.samples[safeIndex]
  const history = recording.samples.slice(0, safeIndex + 1).flatMap(item => {
    const metric = item.telemetry?.metrics?.process_rss
    return metric?.available && metric.value != null ? [{ time: item.timestamp, rss: metric.value, managed: item.telemetry?.metrics?.managed_cache?.available ? item.telemetry.metrics.managed_cache.value : null }] : []
  }).slice(-120)
  const execution = sample.execution && recording.shared?.execution_plan
    ? { ...sample.execution, plan: recording.shared.execution_plan }
    : sample.execution
  return { sampleIndex: safeIndex, snapshot: { ...offlineSnapshot, ...sample, execution, connection: 'connected', stream: 'disconnected', error: null, health: null, system: null, models: null, config: null, session: null, history } as Partial<RuntimeState> }
}

export const useDemoStore = create<DemoState>((set, get) => ({
  mode: 'demo', scenarios: [], scenarioId: '', snapshot: offlineSnapshot, recording: null, sampleIndex: 0,
  playing: false, speed: 1, catalogLoading: false, catalogError: '', recordingError: '',
  setMode: mode => set({ mode }),
  loadCatalog: async () => {
    if (get().scenarios.length || get().catalogLoading) return
    set({ catalogLoading: true, catalogError: '' })
    try {
      const response = await fetch('/demo/recordings/index.json', { cache: 'no-cache' })
      if (!response.ok) throw new Error(`Demo catalog returned HTTP ${response.status}`)
      const payload = await response.json() as { schema_version: number; scenarios: DemoScenario[] }
      if (payload.schema_version !== 1 || !Array.isArray(payload.scenarios)) throw new Error('Unsupported demo catalog version')
      set({ scenarios: payload.scenarios })
      const first = payload.scenarios.find(item => item.available)
      if (first) await get().selectScenario(first.id)
    } catch (error) {
      set({ catalogError: error instanceof Error ? error.message : 'Demo recordings unavailable' })
    } finally { set({ catalogLoading: false }) }
  },
  selectScenario: async id => {
    const scenario = get().scenarios.find(item => item.id === id)
    if (!scenario) return
    set({ scenarioId: id, playing: false, recording: null, snapshot: offlineSnapshot, sampleIndex: 0, recordingError: '' })
    if (!scenario.available || !scenario.file) return
    try {
      const response = await fetch(`/demo/recordings/${encodeURIComponent(scenario.file)}`)
      if (!response.ok) throw new Error(`Recording returned HTTP ${response.status}`)
      const recording = await response.json() as Recording
      if (recording.schema !== 'memflow.recording' || recording.schema_version !== 1 || recording.scenario_id !== id || !recording.samples.length) throw new Error('Recording format is invalid or unsupported')
      set({ recording, ...updateAt(recording, 0) })
    } catch (error) { set({ recordingError: error instanceof Error ? error.message : 'Unable to load recording' }) }
  },
  setIndex: index => set(state => updateAt(state.recording, index)),
  setPlaying: playing => set({ playing }),
  setSpeed: speed => set({ speed }),
  advance: () => set(state => {
    if (!state.recording) return { playing: false }
    const next = state.sampleIndex + 1
    if (next >= state.recording.samples.length) return { playing: false }
    return updateAt(state.recording, next)
  }),
}))
