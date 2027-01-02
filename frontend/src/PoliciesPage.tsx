import { useEffect, useMemo, useRef, useState } from 'react'
import { Download, RotateCcw, Upload } from 'lucide-react'
import { api } from './lib/api'
import { useRuntimeStore } from './store/useRuntimeStore'
import { useDemoStore } from './store/useDemoStore'
import type { BenchmarkResult, BenchmarksResponse, ConfigCapabilitiesResponse, ConfigFieldCapability } from './types/api'
import { EmptyState, Panel } from './components/ui'

const policyNotes: Record<string, string> = {
  fifo: 'Evicts the oldest resident tensor. Cheap decisions; it does not account for reuse.',
  lru: 'Evicts the least recently accessed tensor. Reacts to recent reuse; repeated scans can displace useful weights.',
  lfu: 'Evicts the least frequently accessed tensor. Favors recurring weights; old frequency can lag changing workloads.',
  adaptive: 'Combines observed frequency, reload cost, execution urgency and tensor size. Extra bookkeeping may outweigh benefits on small workloads.',
}
const labels: Record<string, string> = {
  profile: 'Optimization profile', policy: 'Eviction policy', budget_bytes: 'Managed memory budget', prefetch_depth: 'Prefetch depth',
  prefetch_enabled: 'Background prefetch', predictive_scheduling: 'Predictive scheduling',
  quantization_enabled: 'Quantized storage enabled', min_budget_bytes: 'Minimum budget', max_budget_bytes: 'Maximum budget',
  budget_cooldown_seconds: 'Budget cooldown', budget_smoothing: 'Pressure smoothing',
  kv_cache: 'Incremental KV cache', kv_block_size: 'KV block size', kv_budget_bytes: 'KV RAM budget',
  quantization: 'Weight storage', device: 'Computation device', telemetry_interval_seconds: 'Telemetry interval',
  scheduling_lookahead: 'Scheduler lookahead', dynamic_budget: 'Dynamic budget',
  adaptive_coefficients: 'Adaptive coefficients', kv_policy: 'KV-cache policy',
}
const inputClass = 'control mono disabled:cursor-not-allowed disabled:opacity-50'
const formatBytes = (value: number | null | undefined) => value == null ? 'Unavailable' : value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(1)} MiB` : `${(value / 1024).toFixed(1)} KiB`
const formatRate = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(value * 100).toFixed(1)}%`
const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

function validate(draft: Record<string, unknown>, fields: ConfigCapabilitiesResponse['fields']) {
  const errors: Record<string, string> = {}
  const payload: Record<string, unknown> = {}
  for (const [key, capability] of Object.entries(fields)) {
    if (!capability.editable || key === 'model') continue
    const value = draft[key]
    if (value == null || value === '') {
      if (capability.nullable) payload[key] = null
      else errors[key] = 'A value is required.'
      continue
    }
    if (typeof value === 'boolean') {
      if (typeof value !== 'boolean') errors[key] = 'Choose enabled or disabled.'
      else payload[key] = value
    } else if (capability.choices) {
      if (!capability.choices.includes(value as string)) errors[key] = 'Choose a supported option.'
      else payload[key] = value
    } else {
      const number = typeof value === 'number' ? value : Number(value)
      if (!Number.isFinite(number) || (!['telemetry_interval_seconds', 'budget_cooldown_seconds', 'budget_smoothing'].includes(key) && !Number.isSafeInteger(number))) errors[key] = 'Enter a valid number.'
      else if (capability.minimum != null && number < capability.minimum) errors[key] = `Minimum: ${capability.minimum}.`
      else if (capability.maximum != null && number > capability.maximum) errors[key] = `Maximum: ${capability.maximum}.`
      else payload[key] = number
    }
  }
  return { errors, payload }
}

function downloadJson(name: string, value: unknown) {
  if (isRecord(value) && isRecord(value.config)) {
    const editable = { ...value.config }
    delete editable.model
    value = { config: editable }
  }
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2) + '\n'], { type: 'application/json' }))
  const link = document.createElement('a'); link.href = url; link.download = name; link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function PoliciesPage() {
  const demoMode = useDemoStore(state => state.mode === 'demo')
  const { config, health, connection, updateConfig } = useRuntimeStore()
  const [capabilities, setCapabilities] = useState<ConfigCapabilitiesResponse | null>(null)
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null)
  const [draft, setDraft] = useState<Record<string, unknown>>({})
  const [dirty, setDirty] = useState(false)
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState('')
  const [loadError, setLoadError] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (demoMode) { setLoadError('Policy editing is disabled during recorded playback.'); return }
    let alive = true
    Promise.allSettled([api.configCapabilities(), api.benchmarks()]).then(([caps, data]) => {
      if (!alive) return
      if (caps.status === 'fulfilled') setCapabilities(caps.value)
      else setLoadError('Configuration constraints are unavailable; editing is disabled.')
      if (data.status === 'fulfilled') setBenchmarks(data.value)
    })
    return () => { alive = false }
  }, [demoMode])
  useEffect(() => { if (!dirty && config) setDraft({ ...config.config }) }, [config, dirty])

  const active = config?.config || {}
  const fields = capabilities?.fields || {}
  const { errors, payload } = useMemo(() => validate(draft, fields), [draft, fields])
  const hasErrors = Object.keys(errors).length > 0
  const running = health?.status === 'running' || health?.status === 'cancelling'
  const blocked = demoMode || connection !== 'connected' || running || saving || !capabilities || !config
  const setField = (key: string, value: unknown) => { setDraft(previous => ({ ...previous, [key]: value })); setDirty(true); setMessage('') }
  const reset = () => { setDraft({ ...active }); setDirty(false); setMessage('Draft reset to saved backend configuration.') }
  const apply = async () => {
    if (blocked || hasErrors) return
    setSaving(true); setMessage('')
    try { await updateConfig(Object.fromEntries(Object.entries(payload).filter(([key, value]) => value !== active[key]))); setDirty(false); setMessage('Saved for the next inference session.') }
    catch (error) { setMessage(error instanceof Error ? error.message : 'Unable to save configuration.') }
    finally { setSaving(false) }
  }
  const importFile = async (file?: File) => {
    if (!file || blocked) return
    try {
      const parsed: unknown = JSON.parse(await file.text())
      const incoming = isRecord(parsed) && isRecord(parsed.config) ? parsed.config : parsed
      if (!isRecord(incoming)) throw new Error('Expected a JSON configuration object.')
      for (const key of Object.keys(incoming)) {
        if (!fields[key]?.editable && !(key === 'model' && incoming[key] === active.model)) throw new Error(`Unsupported or read-only setting: ${key}`)
      }
      const next = { ...active, ...incoming }
      const checked = validate(next, fields)
      if (Object.keys(checked.errors).length) throw new Error(`Invalid setting: ${Object.keys(checked.errors).join(', ')}`)
      setDraft(next); setDirty(true); setMessage('Imported into draft. Review and apply to save.')
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Unable to import JSON.') }
    if (fileInput.current) fileInput.current.value = ''
  }

  return <div className="mx-auto max-w-[1500px] space-y-5 p-5 sm:p-8">
    <div><p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">Runtime configuration</p><h1 className="mt-2 text-2xl font-semibold tracking-tight">Optimization Policies</h1><p className="mt-2 text-sm text-zinc-500">Configure the next GPT-2 session and compare recorded policy measurements.</p></div>
    <div className="grid gap-3 sm:grid-cols-3"><Summary label="Backend" value={connection === 'connected' ? 'Connected' : 'Disconnected'} /><Summary label="Saved policy" value={String(active.policy || 'Unavailable').toUpperCase()} /><Summary label="Draft" value={dirty ? 'Unsaved changes' : 'Matches saved configuration'} /></div>
    {running && <p role="status" className="rounded-md border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">Inference is active. Configuration editing is locked until the session finishes.</p>}
    {loadError && <p role="alert" className="text-sm text-red-400">{loadError}</p>}
    <div className="grid gap-5 xl:grid-cols-[minmax(0,1.5fr)_minmax(300px,0.8fr)]">
      <div className="space-y-5">
        <Panel title="Optimization profile" description="Presets choose supported engine defaults; individual changes make a custom run."><FieldShell name="profile" field={fields.profile}><select className={inputClass} value={String(draft.profile ?? 'balanced')} disabled={blocked} onChange={event => setField('profile', event.target.value)}>{(fields.profile?.choices || []).map(value => <option key={String(value)} value={String(value)}>{String(value)}</option>)}</select></FieldShell></Panel>
        <Panel title="Eviction strategy" description="Only unpinned resident tensors can be evicted. The choice applies when the next model session loads."><div className="grid gap-3 sm:grid-cols-2">{(['fifo', 'lru', 'lfu', 'adaptive'] as const).map(policy => <button key={policy} type="button" disabled={blocked} onClick={() => setField('policy', policy)} aria-pressed={draft.policy === policy} className={`rounded-md border p-4 text-left transition disabled:cursor-not-allowed disabled:opacity-50 ${draft.policy === policy ? 'border-violet-500 bg-violet-500/10' : 'border-zinc-800 bg-zinc-950 hover:border-zinc-600'}`}><span className="text-sm font-semibold uppercase text-zinc-200">{policy}</span><p className="mt-2 text-xs leading-5 text-zinc-500">{policyNotes[policy]}</p></button>)}</div>{errors.policy && <p className="mt-2 text-xs text-red-400">{errors.policy}</p>}</Panel>
        <Panel title="Computation device" description="CPU is the default. Auto selects MPS when PyTorch reports it available; explicit MPS requires a compatible Mac and build."><FieldShell name="device" field={fields.device}><select className={inputClass} value={String(draft.device ?? 'cpu')} disabled={blocked} onChange={event => setField('device', event.target.value)}>{(fields.device?.choices || ['cpu', 'mps', 'auto']).map(value => <option key={String(value)} value={String(value)}>{String(value).toUpperCase()}</option>)}</select>{errors.device && <p className="mt-1 text-xs text-red-400">{errors.device}</p>}</FieldShell><p className="mt-3 text-xs text-zinc-400">CPU and MPS allocations share physical unified memory on Apple Silicon. Unsupported MPS operations fail explicitly; restart on CPU.</p></Panel>
        <Panel title="Managed memory and scheduling" description="Resident weights, KV blocks, and transfer reservations share this capacity. Activations and runtime allocations are excluded.">
          <div className="grid gap-5 sm:grid-cols-2">
            <NumberField name="budget_bytes" value={draft.budget_bytes} field={fields.budget_bytes} error={errors.budget_bytes} disabled={blocked} onChange={value => setField('budget_bytes', value)} unit="bytes" />
            <NumberField name="prefetch_depth" value={draft.prefetch_depth} field={fields.prefetch_depth} error={errors.prefetch_depth} disabled={blocked} onChange={value => setField('prefetch_depth', value)} unit="operations" />
            <NumberField name="scheduling_lookahead" value={draft.scheduling_lookahead} field={fields.scheduling_lookahead} error={errors.scheduling_lookahead} disabled={blocked} onChange={value => setField('scheduling_lookahead', value)} unit="operations" />
          </div>
          {(['predictive_scheduling', 'prefetch_enabled', 'dynamic_budget'] as const).map(name => <label key={name} className="mt-4 flex items-center gap-3 text-xs text-zinc-300"><input type="checkbox" checked={draft[name] === true} disabled={blocked} onChange={event => setField(name, event.target.checked)} className="accent-violet-500" />{labels[name]}</label>)}
          {draft.dynamic_budget === true && <div className="mt-4 grid gap-5 sm:grid-cols-2"><NumberField name="min_budget_bytes" value={draft.min_budget_bytes} field={fields.min_budget_bytes} error={errors.min_budget_bytes} disabled={blocked} onChange={value => setField('min_budget_bytes', value)} unit="bytes" /><NumberField name="max_budget_bytes" value={draft.max_budget_bytes} field={fields.max_budget_bytes} error={errors.max_budget_bytes} disabled={blocked} onChange={value => setField('max_budget_bytes', value)} unit="bytes" /><NumberField name="budget_cooldown_seconds" value={draft.budget_cooldown_seconds} field={fields.budget_cooldown_seconds} error={errors.budget_cooldown_seconds} disabled={blocked} onChange={value => setField('budget_cooldown_seconds', value)} unit="seconds" /><NumberField name="budget_smoothing" value={draft.budget_smoothing} field={fields.budget_smoothing} error={errors.budget_smoothing} disabled={blocked} onChange={value => setField('budget_smoothing', value)} unit="coefficient" /></div>}
          <p className="mt-3 text-xs leading-5 text-zinc-500">Prefetch needs predictive scheduling, positive depth and lookahead. Dynamic capacity stays within configured limits and may fail to shrink when tensors are pinned.</p>
        </Panel>
        <Panel title="KV cache and weight representation" description="Changes take effect when the model is loaded for a new session."><div className="space-y-5"><FieldShell name="kv_cache" field={fields.kv_cache}><label className="flex items-center gap-3 text-sm text-zinc-300"><input type="checkbox" checked={draft.kv_cache === true} disabled={blocked} onChange={event => setField('kv_cache', event.target.checked)} className="accent-violet-500" /> Enable incremental attention history</label></FieldShell><div className="grid gap-5 sm:grid-cols-2"><NumberField name="kv_block_size" value={draft.kv_block_size} field={fields.kv_block_size} error={errors.kv_block_size} disabled={blocked || !draft.kv_cache} onChange={value => setField('kv_block_size', value)} unit="tokens" /><NumberField name="kv_budget_bytes" value={draft.kv_budget_bytes} field={fields.kv_budget_bytes} error={errors.kv_budget_bytes} disabled={blocked || !draft.kv_cache} onChange={value => setField('kv_budget_bytes', value)} unit="bytes" placeholder="Use weight budget" /></div><FieldShell name="quantization" field={fields.quantization}><select className={inputClass} value={String(draft.quantization ?? 'fp32')} disabled={blocked} onChange={event => setField('quantization', event.target.value)}>{(fields.quantization?.choices || []).map(value => <option key={String(value)} value={String(value)}>{String(value).toUpperCase()}</option>)}</select>{errors.quantization && <p className="mt-1 text-xs text-red-400">{errors.quantization}</p>}</FieldShell><FieldShell name="quantization_enabled" field={fields.quantization_enabled}><label className="flex items-center gap-3 text-xs text-zinc-300"><input type="checkbox" checked={draft.quantization_enabled === true} disabled={blocked || draft.quantization === 'fp32'} onChange={event => setField('quantization_enabled', event.target.checked)} className="accent-violet-500" />Store weights using selected reduced precision</label></FieldShell></div></Panel>
        <Panel title="Telemetry"><NumberField name="telemetry_interval_seconds" value={draft.telemetry_interval_seconds} field={fields.telemetry_interval_seconds} error={errors.telemetry_interval_seconds} disabled={blocked} onChange={value => setField('telemetry_interval_seconds', value)} unit="seconds" /></Panel>
      </div>
      <div className="space-y-5"><Panel title="Draft and active configuration" description="The backend saves settings for future sessions. Inference takes a configuration snapshot at start."><div className="space-y-3 text-xs"><ConfigRow label="Device" active={active.device} draft={draft.device} /><ConfigRow label="Policy" active={active.policy} draft={draft.policy} /><ConfigRow label="Weight budget" active={active.budget_bytes} draft={draft.budget_bytes} suffix=" bytes" /><ConfigRow label="Prefetch depth / lookahead" active={active.prefetch_depth} draft={draft.prefetch_depth} /><ConfigRow label="KV cache" active={active.kv_cache} draft={draft.kv_cache} /><ConfigRow label="KV block size" active={active.kv_block_size} draft={draft.kv_block_size} /><ConfigRow label="KV RAM budget" active={active.kv_budget_bytes} draft={draft.kv_budget_bytes} suffix=" bytes" /><ConfigRow label="Weight storage" active={active.quantization} draft={draft.quantization} /><ConfigRow label="Telemetry interval" active={active.telemetry_interval_seconds} draft={draft.telemetry_interval_seconds} suffix=" s" /></div><div className="mt-5 flex flex-wrap gap-2"><button type="button" disabled={blocked || !dirty || hasErrors} onClick={apply} className="rounded-md bg-violet-500 px-4 py-2 text-xs font-medium text-white disabled:cursor-not-allowed disabled:opacity-40">{saving ? 'Applying…' : 'Apply draft'}</button><button type="button" disabled={blocked || !dirty} onClick={reset} className="inline-flex items-center gap-1 rounded-md border border-zinc-700 px-3 py-2 text-xs text-zinc-300 disabled:opacity-40"><RotateCcw size={13}/>Reset</button><button type="button" disabled={!capabilities} onClick={() => downloadJson('memflow-config.json', { config: draft })} className="inline-flex items-center gap-1 rounded-md border border-zinc-700 px-3 py-2 text-xs text-zinc-300 disabled:opacity-40"><Download size={13}/>Export</button><button type="button" disabled={blocked} onClick={() => fileInput.current?.click()} className="inline-flex items-center gap-1 rounded-md border border-zinc-700 px-3 py-2 text-xs text-zinc-300 disabled:opacity-40"><Upload size={13}/>Import</button><input ref={fileInput} type="file" accept="application/json,.json" className="hidden" onChange={event => void importFile(event.target.files?.[0])} /></div>{message && <p role="status" className="mt-3 break-words text-xs text-zinc-400">{message}</p>}<p className="mt-4 border-t border-zinc-800 pt-4 text-xs leading-5 text-zinc-500">Device, model, policy, budget, prefetch, KV and storage changes require a new inference session and model load. Telemetry interval changes affect the next WebSocket sample.</p></Panel>
        <Panel title="Engine capabilities" description="Settings shown below exist in lower-level components but are not configurable through the current GPT-2 API."><div className="space-y-4">{Object.entries(fields).filter(([, field]) => !field.editable).map(([key, field]) => <div key={key} className="border-b border-zinc-800 pb-3 last:border-0"><div className="flex justify-between gap-3"><span className="text-xs font-medium text-zinc-300">{labels[key] || key}</span><span className="text-[10px] uppercase tracking-wider text-zinc-600">Unavailable</span></div><p className="mt-1 text-xs leading-5 text-zinc-500">{field.reason || field.description}</p></div>)}{!capabilities && <EmptyState title="Waiting for capabilities" description="The backend defines which settings can be edited." />}</div></Panel></div>
    </div>
    <BenchmarkComparison data={benchmarks} />
  </div>
}

function Summary({ label, value }: { label: string; value: string }) { return <div className="rounded-lg border border-zinc-800 bg-[#111113] p-4"><p className="text-[10px] uppercase tracking-wider text-zinc-500">{label}</p><p className="mono mt-2 text-sm text-zinc-200">{value}</p></div> }
function FieldShell({ name, field, children }: { name: string; field?: ConfigFieldCapability; children: React.ReactNode }) { return <div><div className="mb-2 flex items-center justify-between gap-2"><label className="text-xs font-medium text-zinc-300">{labels[name] || name}</label><span className="text-[10px] text-zinc-600">{field?.requires_restart ? 'Next session' : 'No model reload'}</span></div>{children}<p className="mt-2 text-xs leading-5 text-zinc-500">{field?.description || 'Waiting for backend constraints.'}</p></div> }
function NumberField({ name, value, field, error, disabled, onChange, unit, placeholder }: { name: string; value: unknown; field?: ConfigFieldCapability; error?: string; disabled: boolean; onChange: (value: string) => void; unit: string; placeholder?: string }) { return <FieldShell name={name} field={field}><div className="relative"><input className={inputClass} type="number" min={field?.minimum ?? undefined} max={field?.maximum ?? undefined} step={['telemetry_interval_seconds', 'budget_smoothing'].includes(name) ? '0.05' : name === 'budget_cooldown_seconds' ? '0.5' : '1'} value={value == null ? '' : String(value)} placeholder={placeholder} disabled={disabled} onChange={event => onChange(event.target.value)} aria-invalid={Boolean(error)} /><span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-[10px] text-zinc-600">{unit}</span></div>{error && <p className="mt-1 text-xs text-red-400">{error}</p>}</FieldShell> }
function ConfigRow({ label, active, draft, suffix = '' }: { label: string; active: unknown; draft: unknown; suffix?: string }) { const show = (value: unknown) => value == null ? 'Default' : typeof value === 'boolean' ? value ? 'Enabled' : 'Disabled' : `${String(value)}${suffix}`; return <div className="grid grid-cols-[1fr_auto_auto] items-center gap-3 border-b border-zinc-800/70 py-2"><span className="text-zinc-500">{label}</span><span className="mono text-zinc-400" title="Saved backend value">{show(active)}</span><span className={`mono ${String(active ?? '') === String(draft ?? '') ? 'text-zinc-500' : 'text-violet-300'}`} title="Draft value">→ {show(draft)}</span></div> }

function BenchmarkComparison({ data }: { data: BenchmarksResponse | null }) {
  const valid = useMemo(() => (data?.results || []).filter(row => !row.error && typeof row.latency_seconds === 'number'), [data])
  const [workload, setWorkload] = useState('sequential')
  const [budget, setBudget] = useState<number | null>(null)
  const budgets = [...new Set(valid.map(row => row.budget_bytes))].sort((a, b) => a - b)
  const selectedBudget = budget != null && budgets.includes(budget) ? budget : budgets[0]
  const workloads = [...new Set(valid.map(row => row.workload))]
  const selectedWorkload = workloads.includes(workload) ? workload : workloads[0]
  const rows = valid.filter(row => row.budget_bytes === selectedBudget && row.workload === selectedWorkload).sort((a, b) => a.policy.localeCompare(b.policy) || Number(a.prefetch) - Number(b.prefetch))
  const reference = rows[0]
  const comparable = rows.filter(row => row.model_size === reference?.model_size && row.batch_size === reference?.batch_size && row.seed === reference?.seed && row.warmups === reference?.warmups && row.repeats === reference?.repeats)
  return <Panel title="Recorded policy comparison" description="Measured local benchmark results; this tiny sequential Linear model is not GPT-2 generation." action={data?.available ? <span className="text-[10px] text-zinc-500">{data.source}</span> : undefined}>
    {!data?.available ? <EmptyState title="No local benchmark artifacts" description={data?.reason || 'Run the benchmark CLI to record comparable measurements.'} /> : <><div className="mb-4 flex flex-wrap items-end gap-3"><label className="text-xs text-zinc-500">Workload<select className="control mt-1" value={selectedWorkload} onChange={event => setWorkload(event.target.value)}>{workloads.map(value => <option key={value}>{value}</option>)}</select></label><label className="text-xs text-zinc-500">Weight budget<select className="control mt-1" value={selectedBudget} onChange={event => setBudget(Number(event.target.value))}>{budgets.map(value => <option key={value} value={value}>{formatBytes(value)}</option>)}</select></label><p className="pb-1 text-xs text-zinc-500">Model: {reference?.model_size} · batch {reference?.batch_size} · seed {reference?.seed} · {reference?.warmups} warm-ups · {reference?.repeats} measured runs</p></div><div className="overflow-x-auto"><table className="w-full min-w-[780px] text-left text-xs"><thead><tr className="border-b border-zinc-800 text-zinc-500"><th className="pb-3">Policy</th><th className="pb-3">Prefetch</th><th className="pb-3">Latency</th><th className="pb-3">Inference / s</th><th className="pb-3">Peak managed cache</th><th className="pb-3">Peak RSS</th><th className="pb-3">Cache hit rate</th><th className="pb-3">I/O wait</th></tr></thead><tbody>{comparable.map((row: BenchmarkResult) => <tr key={`${row.policy}-${row.prefetch}`} className="border-b border-zinc-800/60"><td className="py-3 font-medium uppercase text-zinc-200">{row.policy}</td><td className="py-3 text-zinc-400">{row.policy === 'standard' ? 'N/A' : row.prefetch ? 'On' : 'Off'}</td><td className="mono py-3 text-zinc-300">{row.latency_seconds == null ? 'Unavailable' : `${(row.latency_seconds * 1000).toFixed(3)} ms`}</td><td className="mono py-3 text-zinc-300">{row.throughput_per_second?.toFixed(0) ?? 'Unavailable'}</td><td className="mono py-3 text-zinc-400">{row.policy === 'standard' ? 'N/A' : formatBytes(row.managed_peak_bytes)}</td><td className="mono py-3 text-zinc-400">{formatBytes(row.peak_rss_bytes)}</td><td className="mono py-3 text-zinc-400">{formatRate(row.cache_hit_rate)}</td><td className="mono py-3 text-zinc-400">{row.prefetch_wait_seconds == null ? 'Unavailable' : `${(row.prefetch_wait_seconds * 1000).toFixed(3)} ms`}</td></tr>)}</tbody></table></div><p className="mt-4 text-xs leading-5 text-zinc-500">Inference/s is the reciprocal of per-inference latency, not tokens/s. Managed peak excludes activations and runtime memory. RSS includes Python and PyTorch. Cache hit rate is unavailable for standard PyTorch. Storage counters reflect logical reads and may be served by the OS file cache. These runs do not establish a universally best policy.</p><p className="mt-2 text-[11px] text-zinc-600">Environment: {String(data.environment?.os || 'Unknown OS')} · PyTorch {String(data.environment?.pytorch || 'unknown')} · {String(data.environment?.logical_cpus || '?')} logical CPUs</p></>}
  </Panel>
}
