import { useEffect, useMemo, useRef, useState } from 'react'
import { Copy, Download, Play, Square } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Link } from 'react-router-dom'
import { Panel, EmptyState, MetricCard } from './components/ui'
import { api } from './lib/api'
import { useRuntimeStore } from './store/useRuntimeStore'
import { useDemoStore } from './store/useDemoStore'
import type { ConfigCapabilitiesResponse, InferenceRuntime, InferenceStart, InferenceSession, ModelDescriptor } from './types/api'

const control = 'control mono disabled:cursor-not-allowed disabled:opacity-50'
const bytes = (value: number | null | undefined) => value == null ? 'Unavailable' : value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(1)} MiB` : `${(value / 1024).toFixed(1)} KiB`
const seconds = (value: number | null | undefined) => value == null ? 'Unavailable' : `${value.toFixed(2)} s`
const rate = (value: number | null | undefined) => value == null ? 'Unavailable' : `${value.toFixed(2)} tok/s`
const percent = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(value * 100).toFixed(1)}%`
const formatTime = (value: unknown) => typeof value === 'number' ? new Date(value * 1000).toLocaleTimeString() : '—'

function numeric(value: string, name: string, minimum: number, maximum: number, integer = true): number {
  const parsed = Number(value)
  if (!value.trim() || !Number.isFinite(parsed) || integer && !Number.isSafeInteger(parsed) || parsed < minimum || parsed > maximum) {
    throw new Error(`${name} must be ${integer ? 'an integer' : 'a number'} from ${minimum} to ${maximum}.`)
  }
  return parsed
}

function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = document.createElement('a'); link.href = url; link.download = name; link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function PlaygroundPage() {
  const demoMode = useDemoStore(state => state.mode === 'demo')
  const { connection, health, models, system, config, telemetry, session, startPending, startInference, stopInference } = useRuntimeStore()
  const [caps, setCaps] = useState<ConfigCapabilitiesResponse | null>(null)
  const [prompt, setPrompt] = useState(session?.prompt || 'MemFlow is')
  const [modelId, setModelId] = useState(session?.model_id || 'gpt2')
  const [maxTokens, setMaxTokens] = useState(String(session?.parameters.max_new_tokens ?? 20))
  const [temperature, setTemperature] = useState(String(session?.parameters.temperature ?? 1))
  const [topK, setTopK] = useState(String(session?.parameters.top_k ?? 0))
  const [topP, setTopP] = useState(String(session?.parameters.top_p ?? 1))
  const [seed, setSeed] = useState(session?.parameters.seed == null ? '' : String(session.parameters.seed))
  const [policy, setPolicy] = useState(session?.runtime.policy || 'adaptive')
  const [budget, setBudget] = useState(String(session?.runtime.budget_bytes ?? ''))
  const [prefetchDepth, setPrefetchDepth] = useState(String(session?.runtime.prefetch_depth ?? 0))
  const [kvCache, setKvCache] = useState(session?.runtime.kv_cache ?? false)
  const [kvBlock, setKvBlock] = useState(String(session?.runtime.kv_block_size ?? 16))
  const [kvBudget, setKvBudget] = useState(session?.runtime.kv_budget_bytes == null ? '' : String(session.runtime.kv_budget_bytes))
  const [quantization, setQuantization] = useState(session?.runtime.quantization || 'fp32')
  const [device, setDevice] = useState(session?.runtime.device || 'cpu')
  const [message, setMessage] = useState('')
  const [now, setNow] = useState(Date.now() / 1000)
  const initialized = useRef(Boolean(session))

  useEffect(() => { if (demoMode) { setCaps(null); return }; api.configCapabilities().then(setCaps).catch(() => setCaps(null)) }, [demoMode])
  useEffect(() => {
    if (initialized.current || !config) return
    const value = config.config
    setPolicy(String(value.policy || 'adaptive'))
    setBudget(String(value.budget_bytes ?? ''))
    setPrefetchDepth(String(value.prefetch_depth ?? 0))
    setKvCache(value.kv_cache === true)
    setKvBlock(String(value.kv_block_size ?? 16))
    setKvBudget(value.kv_budget_bytes == null ? '' : String(value.kv_budget_bytes))
    setQuantization(String(value.quantization || 'fp32'))
    setDevice(String(value.device || 'cpu'))
    initialized.current = true
  }, [config])
  useEffect(() => {
    const available = models?.models.find(item => item.available && item.supported)
    if (available && !models?.models.some(item => item.id === modelId && item.available)) setModelId(available.id)
  }, [models, modelId])
  useEffect(() => { if (health?.status !== 'running' && session?.status !== 'running') return; const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000); return () => window.clearInterval(timer) }, [health?.status, session?.status])

  const selected = models?.models.find(item => item.id === modelId)
  const active = health?.status === 'running' || health?.status === 'cancelling' || session?.status === 'running' || session?.status === 'cancelling'
  const locked = active || startPending || demoMode
  const canStart = connection === 'connected' && Boolean(selected?.available) && Boolean(caps) && Boolean(config) && prompt.trim().length > 0 && !locked && (device !== 'mps' || (system?.system.device_backends as Record<string, boolean> | undefined)?.mps === true)
  const sameSessionMetrics = connection === 'connected' && telemetry?.session_id === session?.session_id ? telemetry?.metrics : undefined
  const metric = (key: string) => { const value = sameSessionMetrics?.[key]; return value?.available ? value.value : null }
  const summary = session?.summary || {}
  const elapsed = session ? active ? Math.max(session.elapsed_seconds, now - session.started_at) : session.elapsed_seconds : null
  const memory = metric('process_rss') ?? summary.peak_rss_bytes ?? session?.peak_rss_bytes
  const cacheHitRate = metric('cache_hit_rate') ?? summary.cache_hit_rate
  const kvHistory = session?.kv_history || []
  const events = useMemo(() => (session?.events || []).filter(event => event.event !== 'token_generated').slice(-40).reverse(), [session])

  const start = async () => {
    setMessage('')
    try {
      if (!selected?.available) throw new Error('Select a locally available GPT-2 checkpoint.')
      if (!caps) throw new Error('Backend configuration constraints are unavailable.')
      const fields = caps.fields
      const limits = (key: string) => ({ min: fields[key]?.minimum ?? 0, max: fields[key]?.maximum ?? Number.MAX_SAFE_INTEGER })
      const weight = limits('budget_bytes'), depth = limits('prefetch_depth'), block = limits('kv_block_size'), kvLimit = limits('kv_budget_bytes')
      if (!fields.policy?.choices?.includes(policy) || !fields.quantization?.choices?.includes(quantization) || !fields.device?.choices?.includes(device)) throw new Error('Unsupported optimization setting.')
      const runtime: InferenceRuntime = {
        budget_bytes: numeric(budget, 'Weight budget', weight.min, weight.max),
        policy,
        prefetch_depth: numeric(prefetchDepth, 'Prefetch depth', depth.min, depth.max),
        kv_cache: kvCache,
        kv_block_size: numeric(kvBlock, 'KV block size', block.min, block.max),
        kv_budget_bytes: kvBudget.trim() ? numeric(kvBudget, 'KV RAM budget', kvLimit.min, kvLimit.max) : null,
        quantization,
        device,
      }
      const request: InferenceStart = {
        model_id: modelId, prompt, runtime,
        max_new_tokens: numeric(maxTokens, 'Maximum new tokens', 1, Math.min(4096, selected.context_length || 4096)),
        temperature: numeric(temperature, 'Temperature', 0.000001, 5, false),
        top_k: numeric(topK, 'Top-k', 0, 50257),
        top_p: numeric(topP, 'Top-p', 0.000001, 1, false),
        seed: seed.trim() ? numeric(seed, 'Random seed', 0, Number.MAX_SAFE_INTEGER) : null,
      }
      await startInference(request)
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Unable to start generation.') }
  }
  const stop = async () => { try { await stopInference() } catch (error) { setMessage(error instanceof Error ? error.message : 'Unable to stop generation.') } }
  const copy = async (value: string, label: string) => { try { await navigator.clipboard.writeText(value); setMessage(`${label} copied.`) } catch { setMessage(`Unable to copy ${label.toLowerCase()}.`) } }
  const exportName = `memflow-${session?.session_id.slice(0, 8) || 'session'}`

  return <div className="mx-auto max-w-[1700px] space-y-5 p-5 sm:p-8">
    <div><p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">Local inference experiment</p><h1 className="mt-2 text-2xl font-semibold tracking-tight">Inference Playground</h1><p className="mt-2 text-sm text-zinc-500">{demoMode ? 'Generation controls are disabled during recorded playback. Use the timeline to inspect measured serving telemetry.' : 'Run the local MemFlow engine and inspect generation, memory, and scheduling as they occur.'}</p></div>
    {connection !== 'connected' && <p role="alert" className="rounded-md border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">Backend disconnected. Generation controls are unavailable; the last displayed output is retained.</p>}
    <div className="grid gap-5 xl:grid-cols-[minmax(360px,0.85fr)_minmax(0,1.4fr)]">
      <div className="space-y-5">
        <Panel title="Model and prompt" description="Only server-discovered GPT-2 safetensors checkpoints can run."><div className="space-y-4"><Control label="Model"><select className={control} value={modelId} disabled={locked || connection !== 'connected'} onChange={event => setModelId(event.target.value)}>{!models?.models.length && <option value="gpt2">Waiting for models</option>}{models?.models.map(model => <option key={model.id} value={model.id} disabled={!model.available}>{model.label} · {model.available ? model.source : 'checkpoint missing'}</option>)}</select></Control>{selected?.available ? <p className="text-xs text-zinc-500">{device.toUpperCase()} · context {selected.context_length ?? 'unknown'} tokens · {selected.source}</p> : <p className="text-xs leading-5 text-amber-300">No complete local GPT-2 checkpoint found. Place config.json, model.safetensors, and tokenizer files in models/gpt2/ or cache GPT-2 with Hugging Face Hub.</p>}<Control label="Prompt"><textarea className={`${control} min-h-44 resize-y font-sans leading-6`} value={prompt} disabled={locked} onChange={event => setPrompt(event.target.value)} spellCheck={false} placeholder="Enter the prompt to tokenize and execute locally." /></Control></div></Panel>
        <Panel title="Generation parameters" description="Defaults use greedy decoding. Sampling activates when temperature, top-k, top-p, or seed differs from the defaults."><div className="grid gap-4 sm:grid-cols-2"><NumberControl label="Maximum new tokens" value={maxTokens} onChange={setMaxTokens} disabled={locked} min={1} max={Math.min(4096, selected?.context_length || 4096)} /><NumberControl label="Temperature" value={temperature} onChange={setTemperature} disabled={locked} min={0.000001} max={5} step="0.1" /><NumberControl label="Top-k (0 = off)" value={topK} onChange={setTopK} disabled={locked} min={0} max={50257} /><NumberControl label="Top-p" value={topP} onChange={setTopP} disabled={locked} min={0.000001} max={1} step="0.05" /><NumberControl label="Random seed (optional)" value={seed} onChange={setSeed} disabled={locked} min={0} max={Number.MAX_SAFE_INTEGER} /></div></Panel>
        <Panel title="Computation device" description="CPU is the default; auto selects MPS only when available. MPS failures require a fresh CPU run."><Control label="Device"><select className={control} value={device} disabled={locked} onChange={event => setDevice(event.target.value)}>{(caps?.fields.device?.choices || ['cpu', 'mps', 'auto']).map(value => <option key={String(value)} value={String(value)} disabled={value === 'mps' && (system?.system.device_backends as Record<string, boolean> | undefined)?.mps !== true}>{String(value).toUpperCase()}</option>)}</select></Control><p className="mt-3 text-xs text-zinc-400">MPS available: {(system?.system.device_backends as Record<string, boolean> | undefined)?.mps === true ? 'yes' : 'no or unknown'}. CPU and MPS use shared physical memory.</p></Panel>
        <Panel title="Memory and optimization" description="These controls apply only to this run; saved settings remain in Optimization Policies."><div className="grid gap-4 sm:grid-cols-2"><NumberControl label="Managed capacity (bytes)" value={budget} onChange={setBudget} disabled={locked} min={caps?.fields.budget_bytes?.minimum ?? 1} /><Control label="Eviction policy"><select className={control} value={policy} onChange={event => setPolicy(event.target.value)} disabled={locked}>{(caps?.fields.policy?.choices || ['fifo', 'lru', 'lfu', 'adaptive']).map(value => <option key={String(value)} value={String(value)}>{String(value).toUpperCase()}</option>)}</select></Control><NumberControl label="Prefetch depth" value={prefetchDepth} onChange={setPrefetchDepth} disabled={locked} min={0} max={caps?.fields.prefetch_depth?.maximum ?? 12} /><Control label="Weight storage"><select className={control} value={quantization} onChange={event => setQuantization(event.target.value)} disabled={locked}>{(caps?.fields.quantization?.choices || ['fp32', 'fp16', 'int8']).map(value => <option key={String(value)} value={String(value)}>{String(value).toUpperCase()}</option>)}</select></Control></div><label className="mt-4 flex items-center gap-2 text-xs text-zinc-300"><input type="checkbox" checked={kvCache} disabled={locked} onChange={event => setKvCache(event.target.checked)} className="accent-violet-500" />Enable incremental KV cache</label>{kvCache && <div className="mt-4 grid gap-4 sm:grid-cols-2"><NumberControl label="KV block size (tokens)" value={kvBlock} onChange={setKvBlock} disabled={locked} min={caps?.fields.kv_block_size?.minimum ?? 1} max={caps?.fields.kv_block_size?.maximum ?? 1024} /><NumberControl label="KV RAM budget (bytes, optional)" value={kvBudget} onChange={setKvBudget} disabled={locked} min={caps?.fields.kv_budget_bytes?.minimum ?? 1} /></div>}<p className="mt-4 text-xs leading-5 text-zinc-500">Resident weights, KV blocks, and in-flight reservations share managed capacity. Activations and runtime overhead are excluded. Depth 0 disables background prefetch. <Link to="/policies" className="text-violet-400 hover:underline">Policy details</Link></p></Panel>
        <div className="flex flex-wrap items-center gap-3"><button type="button" disabled={!canStart} onClick={() => void start()} className="inline-flex items-center gap-2 rounded-md bg-violet-500 px-4 py-2 text-sm font-medium text-white disabled:cursor-not-allowed disabled:opacity-40"><Play size={15}/>{startPending ? 'Starting…' : 'Start Generation'}</button><button type="button" disabled={!active || health?.status === 'cancelling'} onClick={() => void stop()} className="inline-flex items-center gap-2 rounded-md border border-zinc-700 px-4 py-2 text-sm text-zinc-300 disabled:cursor-not-allowed disabled:opacity-40"><Square size={14}/>Stop Generation</button><span className="mono text-xs text-zinc-500">{session?.status || health?.status || 'idle'}</span></div>
        {message && <p role="status" className="break-words text-xs text-amber-300">{message}</p>}
      </div>
      <div className="space-y-5">
        <Panel title="Generated output" description={session ? `Session ${session.session_id.slice(0, 8)} · ${session.model_id} · ${session.generated_tokens} generated tokens` : 'Text appears here as actual tokens finish executing.'} action={session && <span className="mono text-xs text-zinc-500">{seconds(elapsed)}</span>}>
          {!session ? <EmptyState title="No session yet" description="Choose a locally available checkpoint and start generation." /> : <><div className="max-h-[480px] min-h-44 overflow-y-auto rounded-md border border-zinc-800 bg-zinc-950 p-4 text-sm leading-7"><div className="mb-3 border-b border-zinc-800 pb-3 text-xs text-zinc-500">Prompt <span className="ml-2 whitespace-pre-wrap text-zinc-400">{session.prompt}</span></div><div aria-live="polite" className="whitespace-pre-wrap break-words text-zinc-100">{session.generated_text || <span className="text-zinc-600">{session.status === 'error' ? 'Generation failed.' : session.generated_tokens ? 'Generated tokens have no visible decoded text.' : 'Waiting for first token…'}</span>}</div></div>{session.error && <p role="alert" className="mt-3 break-words text-xs text-red-400">{session.error}</p>}<div className="mt-4 flex flex-wrap gap-2"><Action onClick={() => void copy(session.generated_text, 'Generated text')} label="Copy text" icon={Copy} disabled={!session.generated_text} /><Action onClick={() => download(`${exportName}.txt`, session.prompt + session.generated_text, 'text/plain')} label="Export text" icon={Download} disabled={!session.generated_text} /><Action onClick={() => void copy(JSON.stringify(session.summary, null, 2), 'Session metrics')} label="Copy metrics" icon={Copy} disabled={!Object.keys(summary).length} /><Action onClick={() => download(`${exportName}.json`, JSON.stringify(session, null, 2) + '\n', 'application/json')} label="Export session JSON" icon={Download} /></div></>}
        </Panel>
        <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-5"><MetricCard label="Tokens / second" value={rate(session?.tokens_per_second)} detail="After first token" /><MetricCard label="Time to first token" value={seconds(session?.time_to_first_token)} detail="Includes model loading" /><MetricCard label="Process RSS" value={bytes(memory)} detail="Current or sampled peak" /><MetricCard label="Managed weights" value={bytes(metric('managed_weight_memory') ?? summary.peak_managed_bytes)} detail="Resident or peak weight cache" /><MetricCard label="Cache hit rate" value={percent(cacheHitRate)} detail="Weight cache" /></div>
        <Panel title="KV-cache growth" description="Observed logical, resident and offloaded bytes per generated token. Resident KV blocks share managed capacity with weights; logical KV size may include disk-backed history.">{!session?.runtime.kv_cache ? <EmptyState title="KV cache disabled" description="Enable the optional incremental cache to observe its growth." /> : !kvHistory.length ? <EmptyState title="Waiting for KV measurements" description="Samples arrive after generated tokens complete." /> : <ResponsiveContainer width="100%" height={230}><AreaChart data={kvHistory}><CartesianGrid stroke="#27272a" strokeDasharray="3 3"/><XAxis dataKey="token" tick={{ fill: '#71717a', fontSize: 11 }} /><YAxis tickFormatter={value => bytes(Number(value))} tick={{ fill: '#71717a', fontSize: 11 }} /><Tooltip contentStyle={{ background: '#18181b', border: '1px solid #3f3f46' }} formatter={value => bytes(Number(value))} labelFormatter={value => `Token ${value}`} /><Legend /><Area name="Logical" type="monotone" dataKey="logical_bytes" stroke="#8B5CF6" fill="#8B5CF6" fillOpacity={0.1} /><Area name="Resident" type="monotone" dataKey="resident_bytes" stroke="#34d399" fill="none" /><Area name="Offloaded" type="monotone" dataKey="offloaded_bytes" stroke="#f59e0b" fill="none" /></AreaChart></ResponsiveContainer>}</Panel>
        <div className="grid gap-5 2xl:grid-cols-2"><Panel title="Execution events" description="Actual backend loading, storage-read, prefetch and eviction counters. Storage reads are logical, not physical SSD reads.">{!events.length ? <EmptyState title="No events yet" description="Event history appears when inference begins." /> : <div className="max-h-64 space-y-2 overflow-y-auto">{events.map((event, index) => <div key={String(event.id ?? index)} className="flex justify-between gap-3 border-b border-zinc-800/60 pb-2 text-xs"><div><span className="text-zinc-300">{String(event.event)}</span><p className="mt-1 text-zinc-600">{event.bytes_read != null ? `${bytes(Number(event.bytes_read))} logical read` : event.bytes_loaded != null ? `${bytes(Number(event.bytes_loaded))} prefetched` : event.count != null ? `${event.count} tensors` : event.message != null ? String(event.message) : '—'}</p></div><span className="mono shrink-0 text-zinc-600">{formatTime(event.timestamp)}</span></div>)}</div>}</Panel><Panel title="Session summary" description="Final measurements remain visible after leaving this page.">{!session || !['completed', 'cancelled', 'error'].includes(session.status) ? <EmptyState title="Session in progress" description="Final measurements appear when the worker exits." /> : <div className="space-y-2 text-xs"><SummaryRow label="Status" value={session.status} /><SummaryRow label="Generated tokens" value={String(summary.generated_tokens ?? session.generated_tokens)} /><SummaryRow label="Total elapsed" value={seconds(summary.elapsed_seconds)} /><SummaryRow label="Model loading" value={seconds(summary.load_seconds)} /><SummaryRow label="Time to first token" value={seconds(summary.time_to_first_token)} /><SummaryRow label="Throughput" value={rate(summary.tokens_per_second)} /><SummaryRow label="Peak sampled RSS" value={bytes(summary.peak_rss_bytes)} /><SummaryRow label="Peak managed weights" value={bytes(summary.peak_managed_bytes)} /><SummaryRow label="Cache hit rate" value={percent(summary.cache_hit_rate)} /><SummaryRow label="Evictions" value={summary.eviction_count == null ? 'Unavailable' : String(summary.eviction_count)} /><SummaryRow label="Logical storage reads" value={bytes(summary.logical_bytes_read)} /></div>}</Panel></div>
      </div>
    </div>
  </div>
}

function Control({ label, children }: { label: string; children: React.ReactNode }) { return <label className="block"><span className="mb-2 block text-xs font-medium text-zinc-400">{label}</span>{children}</label> }
function NumberControl({ label, value, onChange, disabled, min, max, step }: { label: string; value: string; onChange: (value: string) => void; disabled: boolean; min: number; max?: number; step?: string }) { return <Control label={label}><input className={control} type="number" value={value} onChange={event => onChange(event.target.value)} disabled={disabled} min={min} max={max} step={step || '1'} /></Control> }
function Action({ onClick, label, icon: Icon, disabled = false }: { onClick: () => void; label: string; icon: typeof Copy; disabled?: boolean }) { return <button type="button" onClick={onClick} disabled={disabled} className="inline-flex items-center gap-1 rounded-md border border-zinc-700 px-3 py-2 text-xs text-zinc-300 disabled:opacity-40"><Icon size={13}/>{label}</button> }
function SummaryRow({ label, value }: { label: string; value: string }) { return <div className="flex justify-between gap-3 border-b border-zinc-800/60 pb-2"><span className="text-zinc-500">{label}</span><span className="mono text-right text-zinc-200">{value}</span></div> }
