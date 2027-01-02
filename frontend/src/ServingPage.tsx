import { useCallback, useEffect, useMemo, useState } from 'react'
import { Activity, Boxes, Copy, Database, Layers3, Play, RefreshCw, ServerCog, Square, Timer } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { EmptyState, MetricCard, Panel, StatusIndicator } from './components/ui'
import { api } from './lib/api'
import { useRuntimeStore } from './store/useRuntimeStore'
import { useDemoStore } from './store/useDemoStore'
import type { InferenceRequestRecord, RequestListResponse, RequestScheduling } from './types/api'

const input = 'control mono disabled:cursor-not-allowed disabled:opacity-50'
const bytes = (value: number | null | undefined) => value == null ? 'Unavailable' : value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(1)} MiB` : value >= 1024 ? `${(value / 1024).toFixed(1)} KiB` : `${Math.round(value)} B`
const seconds = (value: number | null | undefined) => value == null ? 'Unavailable' : `${value.toFixed(3)} s`
const pct = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(value * 100).toFixed(1)}%`
const terminal = new Set(['Completed', 'Cancelled', 'Failed'])
const quantile = (values: number[], q: number) => { const sorted = values.filter(Number.isFinite).sort((a, b) => a - b); return sorted.length ? sorted[Math.max(0, Math.ceil(q * sorted.length) - 1)] : null }

export function ServingPage() {
  const demoMode = useDemoStore(state => state.mode === 'demo')
  const replayQueue = useDemoStore(state => {
    const sample = state.recording?.samples[state.sampleIndex] as { request_list?: RequestListResponse } | undefined
    return sample?.request_list || null
  })
  const { connection, stream, telemetry, models } = useRuntimeStore()
  const [queue, setQueue] = useState<RequestListResponse | null>(null)
  const [queueError, setQueueError] = useState('')
  const [schedule, setSchedule] = useState<RequestScheduling | null>(null)
  const [scheduleError, setScheduleError] = useState('')
  const [savingPolicy, setSavingPolicy] = useState(false)
  const [policyDraft, setPolicyDraft] = useState('fifo')
  const [maxWaitDraft, setMaxWaitDraft] = useState('30')
  const [agingDraft, setAgingDraft] = useState('10')
  const [cancelId, setCancelId] = useState('')
  const [inspection, setInspection] = useState<InferenceRequestRecord | null>(null)
  const [inspectionError, setInspectionError] = useState('')
  const [unloading, setUnloading] = useState('')
  const [selectedModel, setSelectedModel] = useState('')
  const [selectedBlock, setSelectedBlock] = useState<number | null>(null)
  const [mappingSequence, setMappingSequence] = useState('')
  const [mappingLayer, setMappingLayer] = useState('')
  const [prompts, setPrompts] = useState(['MemFlow is', 'A local language model can'])
  const [modelId, setModelId] = useState('')
  const [maxTokens, setMaxTokens] = useState('32')
  const [temperature, setTemperature] = useState('0.8')
  const [topP, setTopP] = useState('0.95')
  const [seed, setSeed] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [playgroundIds, setPlaygroundIds] = useState<string[]>([])
  const [playgroundRequests, setPlaygroundRequests] = useState<Record<string, InferenceRequestRecord>>({})
  const activePlaygroundKey = playgroundIds.filter(id => !terminal.has(playgroundRequests[id]?.state || '')).join(',')
  const [playgroundError, setPlaygroundError] = useState('')
  const [copyMessage, setCopyMessage] = useState('')

  const refreshQueue = useCallback(() => {
    if (demoMode || connection !== 'connected') return
    void api.requests(512).then(value => { setQueue(value); setQueueError('') }).catch(error => setQueueError(error instanceof Error ? error.message : 'Request telemetry unavailable'))
  }, [connection, demoMode])
  useEffect(() => {
    if (demoMode) return
    refreshQueue()
    const timer = window.setInterval(refreshQueue, 1500)
    return () => window.clearInterval(timer)
  }, [refreshQueue])
  useEffect(() => {
    if (connection !== 'connected') return
    void api.requestScheduling().then(value => { setSchedule(value); setScheduleError('') }).catch(error => setScheduleError(error instanceof Error ? error.message : 'Scheduling controls unavailable'))
  }, [connection, demoMode])
  useEffect(() => {
    if (!schedule) return
    setPolicyDraft(String(schedule.scheduling.policy || 'fifo'))
    setMaxWaitDraft(String(schedule.scheduling.max_wait_seconds ?? 30))
    setAgingDraft(String(schedule.scheduling.aging_seconds ?? 10))
  }, [schedule])
  useEffect(() => {
    const available = models?.models.find(model => model.available)?.id || ''
    if (available && !models?.models.some(model => model.id === modelId && model.available)) setModelId(available)
    if (available && !selectedModel) setSelectedModel(available)
  }, [models, modelId, selectedModel])
  useEffect(() => {
    if (demoMode || !activePlaygroundKey || connection !== 'connected') return
    const activeIds = activePlaygroundKey.split(',')
    let alive = true
    const refresh = () => Promise.all(activeIds.map(id => api.request(id).catch(() => null))).then(results => {
      if (!alive) return
      setPlaygroundRequests(previous => {
        const next = { ...previous }
        for (const result of results) if (result?.request) next[result.request.request_id] = result.request
        return next
      })
    })
    void refresh()
    const timer = window.setInterval(() => void refresh(), 1200)
    return () => { alive = false; window.clearInterval(timer) }
  }, [activePlaygroundKey, connection, demoMode])

  const management = connection === 'connected' ? telemetry?.model_management : null
  const loadedModels = management ? Object.entries(management.loaded_models) : []
  const chosenLoaded = loadedModels.find(([key, item]) => key === selectedModel || item.model_id === selectedModel) || loadedModels[0]
  const pool = chosenLoaded?.[1].kv_pool || null
  const displayedQueue = demoMode ? replayQueue : queue
  const records = displayedQueue?.requests || []
  const active = displayedQueue?.active_count ?? 0
  const queued = displayedQueue?.queued_count ?? 0
  const counts = useMemo(() => ({
    completed: records.filter(item => item.state === 'Completed').length,
    cancelled: records.filter(item => item.state === 'Cancelled').length,
    failed: records.filter(item => item.state === 'Failed').length,
  }), [records])
  const samples = records.filter(item => item.state === 'Completed')
  const latencies = samples.map(item => item.metrics.end_to_end_seconds).filter((value): value is number => value != null)
  const waits = records.map(item => item.metrics.waiting_seconds).filter((value): value is number => value != null)
  const ttfts = records.map(item => item.metrics.time_to_first_token_seconds).filter((value): value is number => value != null)
  const now = telemetry?.timestamp || Date.now() / 1000
  const completionsPerMinute = records.filter(item => item.state === 'Completed' && item.timestamps.completed_at != null && now - item.timestamps.completed_at <= 60).length
  const hasFullRetention = records.length < 512
  const aggregateThroughput = loadedModels.map(([, item]) => item.batching?.aggregate_tokens_per_second).filter((value): value is number => value != null)
  const throughput = aggregateThroughput.length ? aggregateThroughput.reduce((sum, value) => sum + value, 0) : null
  const queryUtilization = loadedModels.map(([, item]) => item.batching?.query_utilization).filter((value): value is number => value != null)
  const contextUtilization = loadedModels.map(([, item]) => item.batching?.context_utilization).filter((value): value is number => value != null)
  const scheduleData = loadedModels.map(([, item]) => ({ model: item.model_id, prefill: item.batching?.prefill_batches ?? 0, decode: item.batching?.decode_batches ?? 0 }))
  const activeRows = displayedQueue?.active_sessions || []
  const stateOptions = ['All states', 'Queued', 'Admitted', 'Prefilling', 'Decoding', 'Completed', 'Cancelled', 'Failed']
  const [filter, setFilter] = useState('All states')
  const [search, setSearch] = useState('')
  const filteredRecords = records.filter(item => (filter === 'All states' || item.state === filter) && (!search || `${item.request_id} ${item.model_id}`.toLowerCase().includes(search.toLowerCase())))
  const playgroundFinished = playgroundIds.map(id => playgroundRequests[id]).filter((item): item is InferenceRequestRecord => Boolean(item && terminal.has(item.state)))
  const playgroundCompleted = playgroundFinished.filter(item => item.state === 'Completed')
  const playgroundTokens = playgroundCompleted.reduce((sum, item) => sum + item.generated_tokens, 0)
  const playgroundLatency = playgroundCompleted.map(item => item.metrics.end_to_end_seconds).filter((value): value is number => value != null)

  const inspect = async (id: string) => {
    if (demoMode) return
    setInspectionError('')
    try { setInspection((await api.request(id)).request) }
    catch (error) { setInspectionError(error instanceof Error ? error.message : 'Request detail unavailable') }
  }
  const cancel = async (id: string) => {
    if (demoMode) return
    setCancelId(id)
    try { await api.cancelRequest(id); refreshQueue() }
    catch (error) { setQueueError(error instanceof Error ? error.message : 'Could not cancel request') }
    finally { setCancelId('') }
  }
  const saveScheduling = async () => {
    if (!schedule || demoMode) return
    const maxWait = Number(maxWaitDraft), aging = Number(agingDraft)
    if (!Number.isFinite(maxWait) || maxWait <= 0 || !Number.isFinite(aging) || aging <= 0) {
      setScheduleError('Maximum wait and aging intervals must be positive numbers.')
      return
    }
    setSavingPolicy(true); setScheduleError('')
    try { setSchedule(await api.updateRequestScheduling({ policy: policyDraft, max_wait_seconds: maxWait, aging_seconds: aging })) }
    catch (error) { setScheduleError(error instanceof Error ? error.message : 'Could not update scheduling policy') }
    finally { setSavingPolicy(false) }
  }
  const unload = async (id: string) => {
    if (demoMode) return
    setUnloading(id)
    try { await api.unloadModel(id); await useRuntimeStore.getState().refresh() }
    catch (error) { setQueueError(error instanceof Error ? error.message : 'Could not unload model') }
    finally { setUnloading('') }
  }
  const submitPrompts = async () => {
    if (demoMode) return
    setSubmitting(true); setPlaygroundError('')
    try {
      const valid = prompts.map(prompt => prompt.trim()).filter(Boolean)
      if (!valid.length) throw new Error('Enter at least one non-empty prompt.')
      const max = Number(maxTokens), temp = Number(temperature), nucleus = Number(topP), randomSeed = seed.trim() ? Number(seed) : null
      if (!Number.isInteger(max) || max < 1 || max > 4096 || !Number.isFinite(temp) || temp <= 0 || temp > 5 || !Number.isFinite(nucleus) || nucleus <= 0 || nucleus > 1 || randomSeed != null && (!Number.isSafeInteger(randomSeed) || randomSeed < 0)) throw new Error('Generation parameters are outside supported ranges.')
      const responses = await Promise.all(valid.map(prompt => api.submitRequest({ model_id: modelId, prompt, max_new_tokens: max, temperature: temp, top_p: nucleus, top_k: 0, seed: randomSeed })))
      const ids = responses.map(value => (value.request as { request_id: string }).request_id)
      setPlaygroundIds(ids); setPlaygroundRequests({}); refreshQueue()
    } catch (error) { setPlaygroundError(error instanceof Error ? error.message : 'Could not submit prompts') }
    finally { setSubmitting(false) }
  }
  const copy = async (value: string) => {
    try { await navigator.clipboard.writeText(value); setCopyMessage('Copied endpoint example.') }
    catch { setCopyMessage('Clipboard is unavailable in this browser.') }
  }

  return <div className="mx-auto max-w-[1600px] space-y-5 p-5 sm:p-8">
    <header><p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">Request serving and resource allocation</p><h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100">Serving Overview</h1><p className="mt-2 text-sm text-zinc-500">{demoMode ? 'Recorded local request lifecycle, scheduler activity, KV allocation, and model telemetry.' : 'Live request lifecycle, scheduler activity, KV allocation, and local model instances.'}</p></header>
    <div className="flex flex-wrap items-center justify-between gap-3"><StatusIndicator status={connection === 'connected' ? (stream === 'connected' ? 'online' : 'idle') : connection === 'checking' ? 'idle' : 'offline'} label={connection !== 'connected' ? connection === 'checking' ? 'Connecting to backend' : 'Serving telemetry disconnected' : stream === 'connected' ? 'Live WebSocket telemetry' : 'REST polling · WebSocket reconnecting'} />{queueError && <span role="alert" className="text-xs text-red-300">{queueError}</span>}</div>
    {connection === 'disconnected' ? <EmptyState title="Serving data unavailable" description="Reconnect to the local MemFlow API to load request and model telemetry."/> : null}
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-6">
      <MetricCard label="Active requests" value={displayedQueue ? String(active) : 'Unavailable'} icon={Activity} tone="green"/>
      <MetricCard label="Queued requests" value={displayedQueue ? String(queued) : 'Unavailable'} icon={Timer}/>
      <MetricCard label="Completed · retained" value={displayedQueue ? String(counts.completed) : 'Unavailable'} icon={Play} tone="green"/>
      <MetricCard label="Cancelled · retained" value={displayedQueue ? String(counts.cancelled) : 'Unavailable'} icon={Square} tone="amber"/>
      <MetricCard label="Failed · retained" value={displayedQueue ? String(counts.failed) : 'Unavailable'} icon={Activity} tone="amber"/>
      <MetricCard label="Aggregate throughput" value={throughput == null ? 'Unavailable' : `${throughput.toFixed(2)} tok/s`} detail="Sum of active model batch-engine measurements" icon={Activity}/>
    </div>
    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <MetricCard label="Completions / minute" value={!displayedQueue ? 'Unavailable' : hasFullRetention ? String(completionsPerMinute) : 'Unavailable'} detail="Completed requests in the last 60 seconds from retained request records" icon={Activity}/>
      <MetricCard label="P50 latency" value={latencies.length >= 5 ? seconds(quantile(latencies, .5)) : 'Unavailable'} detail={`${latencies.length} completed latency samples; at least 5 required`} icon={Timer}/>
      <MetricCard label="P95 latency" value={latencies.length >= 20 ? seconds(quantile(latencies, .95)) : 'Unavailable'} detail={`${latencies.length} completed latency samples; at least 20 required`} icon={Timer}/>
      <MetricCard label="P99 latency" value={latencies.length >= 100 ? seconds(quantile(latencies, .99)) : 'Unavailable'} detail={`${latencies.length} completed latency samples; at least 100 required`} icon={Timer}/>
      <MetricCard label="Median queue wait" value={waits.length ? seconds(quantile(waits, .5)) : 'Unavailable'} detail={`${waits.length} retained request samples`} icon={Timer}/>
      <MetricCard label="Median time to first token" value={ttfts.length ? seconds(quantile(ttfts, .5)) : 'Unavailable'} detail={`${ttfts.length} retained requests with a first-token timestamp`} icon={Timer}/>
      <MetricCard label="Batch query utilization" value={queryUtilization.length ? pct(Math.max(...queryUtilization)) : 'Unavailable'} detail="Highest measured utilization across loaded model instances" icon={Boxes}/>
      <MetricCard label="Batch context utilization" value={contextUtilization.length ? pct(Math.max(...contextUtilization)) : 'Unavailable'} detail="Highest measured utilization across loaded model instances" icon={Layers3}/>
    </div>

    <div className="grid gap-5 xl:grid-cols-[1.35fr_1fr]">
      <Panel title="Request lifecycle" description="Request history is bounded to the newest 512 backend records. Inspect a row for generation details and output.">
        {!displayedQueue ? <EmptyState loading={!demoMode && !queueError} title={demoMode ? 'Request trace unavailable' : queueError ? 'Request list unavailable' : 'Loading requests'} description={demoMode ? 'This recording does not include lifecycle samples.' : queueError || 'Reading scheduler request records.'}/> : <>
          <div className="mb-4 flex flex-wrap gap-2"><input disabled={demoMode} aria-label="Search request or model" className={input} value={search} onChange={event => setSearch(event.target.value)} placeholder="Search ID or model"/><select disabled={demoMode} aria-label="Filter request state" className={input} value={filter} onChange={event => setFilter(event.target.value)}>{stateOptions.map(value => <option key={value}>{value}</option>)}</select>{!demoMode && <button type="button" onClick={refreshQueue} className="inline-flex items-center gap-2 rounded border border-zinc-700 px-3 py-2 text-xs text-zinc-300"><RefreshCw size={13}/>Refresh</button>}</div>
          {!filteredRecords.length ? <EmptyState title={demoMode ? 'No request sample at this position' : 'No matching requests'} description={demoMode ? 'Seek to a captured request lifecycle sample.' : 'Submit prompts below or adjust the request filters.'}/> : <div className="max-h-[520px] overflow-auto"><table className="w-full min-w-[900px] text-left text-xs"><thead className="sticky top-0 bg-[#111113]"><tr className="border-b border-zinc-800 text-zinc-500"><th className="pb-3">Request</th><th className="pb-3">Model</th><th className="pb-3">State</th><th className="pb-3">Wait</th><th className="pb-3">TTFT</th><th className="pb-3">Latency</th><th className="pb-3">Tokens</th><th className="pb-3">Actions</th></tr></thead><tbody>{filteredRecords.slice().reverse().map(item => <tr key={item.request_id} className="border-b border-zinc-800/60"><td className="mono py-3" title={item.request_id}>{item.request_id.slice(0, 12)}</td><td className="py-3 text-zinc-400">{item.model_id}</td><td className={`py-3 ${item.state === 'Failed' ? 'text-red-400' : item.state === 'Completed' ? 'text-emerald-400' : item.state === 'Cancelled' ? 'text-amber-300' : 'text-violet-300'}`}>{item.state}</td><td className="mono py-3 text-zinc-400">{seconds(item.metrics.waiting_seconds)}</td><td className="mono py-3 text-zinc-400">{seconds(item.metrics.time_to_first_token_seconds)}</td><td className="mono py-3 text-zinc-400">{seconds(item.metrics.end_to_end_seconds)}</td><td className="mono py-3 text-zinc-400">{item.generated_tokens}</td><td className="py-2"><button type="button" disabled={demoMode} onClick={() => void inspect(item.request_id)} className="mr-2 rounded border border-zinc-700 px-2 py-1 text-zinc-300 disabled:opacity-40">Inspect</button>{terminal.has(item.state) ? null : <button type="button" disabled={demoMode || cancelId === item.request_id} onClick={() => void cancel(item.request_id)} className="rounded border border-red-900/70 px-2 py-1 text-red-300 disabled:opacity-50">{cancelId === item.request_id ? 'Cancelling…' : 'Cancel'}</button>}</td></tr>)}</tbody></table></div>}
        </>}
      </Panel>
      <div className="space-y-5">
        <Panel title="Active batch composition" description="Actual active request states and most recent engine iteration, grouped by isolated model instance.">
          {!displayedQueue || !management ? <EmptyState loading={!demoMode && connection === 'connected' && !displayedQueue} title={connection === 'connected' ? 'Model telemetry unavailable' : 'Backend disconnected'} description="Batch composition appears when scheduler and model telemetry are available."/> : <div className="space-y-3">{loadedModels.map(([key, item]) => { const instanceIds = new Set(item.sessions.map(session => String(session.session_id))); const requests = activeRows.filter(record => instanceIds.has(record.request_id)); const last = item.batching?.last_batch; return <div key={key} className="rounded border border-zinc-800 bg-zinc-950/50 p-3"><div className="flex items-center justify-between gap-2"><span className="text-sm text-zinc-200">{item.model_id}</span><span className="mono text-xs text-zinc-400">{requests.length} active · {item.batching.peak_batch_size} peak batch</span></div><div className="mt-2 flex flex-wrap gap-2">{requests.length ? requests.map(record => <span key={record.request_id} className="rounded border border-zinc-800 px-2 py-1 text-[11px] text-zinc-400">{record.request_id.slice(0, 9)} · {record.state}</span>) : <span className="text-xs text-zinc-600">No active request</span>}</div><p className="mt-3 text-[11px] text-zinc-500">Last iteration: {last ? `${last.phase} · ${last.batch_size} request(s)` : 'No iteration recorded'}</p></div> })}{!loadedModels.length && <EmptyState title="No loaded model instances" description="Model engines load lazily when an inference request is admitted."/>}</div>}
        </Panel>
        <Panel title="Prefill and decode scheduling" description="Cumulative iteration counts from each loaded ContinuousBatchingEngine; no synthetic samples.">
          {!scheduleData.length ? <EmptyState title="Scheduling activity unavailable" description="No loaded model has emitted batching measurements yet."/> : <ResponsiveContainer width="100%" height={225}><BarChart data={scheduleData} margin={{ left: 0, right: 8, top: 8, bottom: 10 }}><CartesianGrid stroke="#27272a" strokeDasharray="3 3"/><XAxis dataKey="model" tick={{ fill: '#a1a1aa', fontSize: 10 }} tickFormatter={value => String(value).slice(0, 18)}/><YAxis allowDecimals={false} tick={{ fill: '#71717a', fontSize: 10 }}/><Tooltip contentStyle={{ background: '#18181b', border: '1px solid #3f3f46' }}/><Legend/><Bar dataKey="prefill" name="Prefill batches" fill="#8b5cf6" isAnimationActive={false}/><Bar dataKey="decode" name="Decode batches" fill="#34d399" isAnimationActive={false}/></BarChart></ResponsiveContainer>}
        </Panel>
      </div>
    </div>

    <div className="grid gap-5 xl:grid-cols-[1.2fr_1fr]">
      <Panel title="KV-cache physical block pool" description="Click a physical block to inspect allocation. Logical mappings below come from each sequence's actual KV block table." action={loadedModels.length > 0 ? <select aria-label="Model KV pool" className={input} value={chosenLoaded?.[0] || ''} onChange={event => { setSelectedModel(event.target.value); setSelectedBlock(null); setMappingSequence(''); setMappingLayer('') }}>{loadedModels.map(([key, item]) => <option key={key} value={key}>{item.model_id} · {key.slice(-8)}</option>)}</select> : undefined}>
        {!pool ? <EmptyState title="KV pool unavailable" description="KV caching may be disabled, or this model instance has not created KV blocks."/> : <>
          <div className="mb-4 grid gap-3 sm:grid-cols-4"><SmallStat label="Allocated" value={String(pool.physical_blocks)}/><SmallStat label="Shared" value={String(pool.shared_blocks)}/><SmallStat label="Free" value={String(pool.free_blocks)}/><SmallStat label="Offloaded" value={String(pool.offloaded_blocks ?? 0)}/></div>
          {pool.blocks?.length ? <><div className="mb-3 flex flex-wrap gap-3 text-[11px] text-zinc-500"><LegendDot color="bg-emerald-400" label="Resident"/><LegendDot color="bg-amber-400" label="Offloaded"/><LegendDot color="bg-violet-400" label="Shared"/><LegendDot color="bg-zinc-700" label="Free"/></div><div className="grid max-h-64 grid-cols-6 gap-2 overflow-y-auto sm:grid-cols-10 xl:grid-cols-12">{pool.blocks.map(block => { const selected = selectedBlock === block.physical_id; const color = !block.allocated ? 'bg-zinc-800 border-zinc-700' : block.ref_count > 1 ? 'bg-violet-500/70 border-violet-300' : block.offloaded ? 'bg-amber-500/60 border-amber-300' : block.resident ? 'bg-emerald-500/60 border-emerald-300' : 'bg-zinc-700 border-zinc-500'; return <button key={block.physical_id} type="button" title={`Physical ${block.physical_id} · refs ${block.ref_count} · ${block.used_tokens}/${block.capacity_tokens} tokens · ${block.offloaded ? 'offloaded' : block.resident ? 'resident' : block.allocated ? 'allocated' : 'free'}`} onClick={() => setSelectedBlock(block.physical_id)} className={`rounded border p-2 text-center text-[10px] text-zinc-100 ${color} ${selected ? 'ring-2 ring-white' : ''}`}>P{block.physical_id}</button> })}</div>{selectedBlock != null && <p className="mt-3 text-xs text-zinc-400">Physical block {selectedBlock}: {pool.blocks.find(item => item.physical_id === selectedBlock)?.used_tokens ?? 0} used tokens · {pool.blocks.find(item => item.physical_id === selectedBlock)?.ref_count ?? 0} references.</p>}</> : <EmptyState title="No physical blocks allocated" description="This pool has no physical block records yet."/>}
          <div className="mt-5 border-t border-zinc-800 pt-4"><h3 className="mb-3 text-xs font-medium text-zinc-300">Logical to physical mappings</h3>{!pool.mappings?.length ? <p className="text-xs text-zinc-500">No sequence block mappings are currently available.</p> : <><div className="mb-3 flex flex-wrap gap-2"><select aria-label="KV sequence" className={input} value={mappingSequence} onChange={event => setMappingSequence(event.target.value)}><option value="">All sequences</option>{[...new Set(pool.mappings.map(item => item.sequence_id))].map(id => <option key={id}>{id}</option>)}</select><select aria-label="KV layer" className={input} value={mappingLayer} onChange={event => setMappingLayer(event.target.value)}><option value="">All layers</option>{[...new Set(pool.mappings.map(item => item.layer))].sort((a, b) => a - b).map(layer => <option key={layer} value={layer}>Layer {layer}</option>)}</select></div><div className="max-h-48 overflow-auto"><table className="w-full text-left text-xs"><thead className="sticky top-0 bg-[#111113] text-zinc-500"><tr><th className="pb-2">Sequence</th><th className="pb-2">Layer</th><th className="pb-2">Logical</th><th className="pb-2">Physical</th><th className="pb-2">Token span</th><th className="pb-2">State</th></tr></thead><tbody>{pool.mappings.filter(row => (!mappingSequence || row.sequence_id === mappingSequence) && (!mappingLayer || row.layer === Number(mappingLayer))).slice(0, 200).map(row => <tr key={`${row.sequence_id}-${row.layer}-${row.logical_index}`} className="border-t border-zinc-800/60"><td className="mono py-2 text-zinc-500">{row.sequence_id.slice(0, 8)}</td><td className="py-2 text-zinc-400">{row.layer}</td><td className="py-2 text-zinc-400">{row.logical_index}</td><td className="mono py-2 text-violet-300">P{row.physical_id}</td><td className="mono py-2 text-zinc-400">{row.start}–{row.end}</td><td className="py-2 text-zinc-500">{row.ref_count > 1 ? 'shared' : row.resident ? 'resident' : 'offloaded'}</td></tr>)}</tbody></table></div></>}</div>
        </>}
      </Panel>
      <div className="space-y-5">
        <Panel title="Prefix cache" description="Exact-token GPT-2 prefix reuse measurements for the selected loaded instance.">
          {!chosenLoaded ? <EmptyState title="Prefix cache unavailable" description="No model instance is loaded."/> : chosenLoaded[1].prefix_cache ? <div className="grid gap-3 sm:grid-cols-2"><SmallStat label="Hit rate" value={pct(chosenLoaded[1].prefix_cache.hit_rate as number | null)}/><SmallStat label="Reused tokens" value={String(chosenLoaded[1].prefix_cache.reused_tokens ?? 'Unavailable')}/><SmallStat label="Lookups" value={String(chosenLoaded[1].prefix_cache.lookups ?? 'Unavailable')}/><SmallStat label="Entries" value={String(chosenLoaded[1].prefix_cache.entries ?? 'Unavailable')}/></div> : <p className="text-xs text-zinc-500">Prefix cache is disabled for this model instance; hit rate and reused tokens are unavailable.</p>}
        </Panel>
        <Panel title="Request scheduler controls" description="Uses the existing request policy API. Changes apply while the scheduler is idle.">
          {!schedule ? <EmptyState loading={!demoMode && connection === 'connected' && !scheduleError} title={demoMode ? 'Scheduling controls disabled in replay' : scheduleError ? 'Scheduling controls unavailable' : 'Loading scheduling controls'} description={demoMode ? 'Recorded scheduler decisions are shown in the captured telemetry. Live policy changes are disabled.' : scheduleError || 'Reading supported scheduler settings.'}/> : <div className="space-y-4"><div className="grid gap-3 sm:grid-cols-3"><Control label="Request ordering policy"><select className={input} disabled={demoMode || connection !== 'connected' || savingPolicy || (queue?.active_count ?? 0) > 0 || (queue?.queued_count ?? 0) > 0} value={policyDraft} onChange={event => setPolicyDraft(event.target.value)}>{['fifo', 'shortest-job', 'priority', 'fair', 'adaptive'].map(policy => <option key={policy}>{policy}</option>)}</select></Control><Control label="Maximum wait seconds"><input className={input} type="number" min="0.01" step="0.5" value={maxWaitDraft} disabled={demoMode || savingPolicy || (queue?.active_count ?? 0) > 0 || (queue?.queued_count ?? 0) > 0} onChange={event => setMaxWaitDraft(event.target.value)}/></Control><Control label="Aging interval seconds"><input className={input} type="number" min="0.01" step="0.5" value={agingDraft} disabled={demoMode || savingPolicy || (queue?.active_count ?? 0) > 0 || (queue?.queued_count ?? 0) > 0} onChange={event => setAgingDraft(event.target.value)}/></Control></div><button type="button" disabled={demoMode || connection !== 'connected' || savingPolicy || (queue?.active_count ?? 0) > 0 || (queue?.queued_count ?? 0) > 0} onClick={() => void saveScheduling()} className="rounded bg-violet-500 px-3 py-2 text-xs font-medium text-white disabled:opacity-40">{savingPolicy ? 'Saving…' : 'Apply scheduler settings'}</button><div className="grid gap-3 sm:grid-cols-3"><SmallStat label="Prefill token budget" value={String(schedule.prefill_token_budget)}/><SmallStat label="Decode token budget" value={String(schedule.decode_token_budget)}/><SmallStat label="Batch token budget" value={String(schedule.batch_token_budget)}/></div>{scheduleError && <p role="alert" className="text-xs text-red-300">{scheduleError}</p>}<p className="text-[11px] text-zinc-500">Changes use the backend's supported policy, maximum-wait and aging settings and are disabled while requests are active or queued.</p></div>}
        </Panel>
      </div>
    </div>

    <Panel title="Multi-model memory management" description="Per-instance managed allocation. Weights, KV blocks and transfer reservations contribute to usage; process RSS is separate.">
      {!management ? <EmptyState loading={connection === 'connected' && !telemetry} title={connection === 'connected' ? 'Model allocation unavailable' : 'Backend disconnected'} description="Model lifecycle telemetry is returned by the backend when available."/> : <>
        <div className="mb-4 grid gap-3 sm:grid-cols-3"><SmallStat label="Global allocated" value={bytes(management.global_memory.allocated_bytes)}/><SmallStat label="Global managed quota" value={bytes(management.global_memory.total_bytes)}/><SmallStat label="Idle policy" value={`${management.eviction_policy} · ${management.idle_timeout_seconds}s`}/></div>
        {!management.registered_models.length ? <EmptyState title="No registered local models" description="Add a supported local GPT-2 checkpoint to the configured models directory."/> : <div className="grid gap-3 lg:grid-cols-2">{management.registered_models.map(model => {
          const instances = loadedModels.filter(([, item]) => item.model_id === model.model_id).map(([, item]) => item)
          const loaded = instances.length > 0
          const used = instances.reduce((sum, item) => sum + item.memory_usage_bytes, 0)
          const quota = instances.reduce((sum, item) => sum + item.quota_bytes, 0) || model.configured_quota_bytes || 0
          const activeCount = instances.reduce((sum, item) => sum + item.active_requests, 0)
          const ratio = quota > 0 ? Math.min(100, used / quota * 100) : 0
          return <div key={model.model_id} className="rounded-md border border-zinc-800 bg-zinc-950/40 p-4">
            <div className="flex flex-wrap items-start justify-between gap-3"><div><p className="text-sm font-medium text-zinc-200">{model.model_id}</p><p className="mt-1 text-xs text-zinc-500">{model.architecture} · context {model.context_length} · {loaded ? `${instances.length} loaded instance(s)` : 'unloaded'}</p></div>{loaded && <button type="button" disabled={demoMode || unloading === model.model_id || activeCount > 0} onClick={() => void unload(model.model_id)} className="rounded border border-zinc-700 px-2 py-1 text-xs text-zinc-300 disabled:opacity-40">{unloading === model.model_id ? 'Unloading…' : activeCount ? `${activeCount} active` : 'Unload idle'}</button>}</div>
            <div className="mt-4 flex justify-between text-xs"><span className="text-zinc-500">Managed usage / quota</span><span className="mono text-zinc-300">{loaded ? `${bytes(used)} / ${bytes(quota)}` : `Unloaded · cap ${quota ? bytes(quota) : 'dynamic'}`}</span></div>
            {loaded && <><div className="mt-2 h-2 overflow-hidden rounded bg-zinc-800"><div className="h-full rounded bg-violet-400" style={{ width: `${ratio}%` }}/></div><div className="mt-3 grid grid-cols-2 gap-2 text-[11px] text-zinc-500"><span>Weights {bytes(instances.reduce((sum, item) => sum + item.weight_resident_bytes, 0))}</span><span>KV {bytes(instances.reduce((sum, item) => sum + item.kv_resident_bytes, 0))}</span><span>Reservations {bytes(instances.reduce((sum, item) => sum + item.temporary_reservations_bytes, 0))}</span><span>Load latency {instances.map(item => seconds(item.load_latency_seconds)).join(' · ')}</span><span>Active requests {activeCount}</span></div></>}
          </div>
        })}</div>}
      </>}
    </Panel>

    <div className="grid gap-5 xl:grid-cols-[1.2fr_1fr]">
      <Panel title="Multi-request inference playground" description="Submit several prompts together; the existing bounded request scheduler handles admission and batching.">
        <div className="grid gap-3 sm:grid-cols-2"><Control label="Local model"><select className={input} disabled={demoMode || connection !== 'connected' || submitting} value={modelId} onChange={event => setModelId(event.target.value)}>{models?.models.filter(item => item.available).map(item => <option key={item.id} value={item.id}>{item.label} · {item.id}</option>)}</select></Control><div className="grid grid-cols-3 gap-2"><Control label="Max tokens"><input className={input} disabled={demoMode} type="number" min="1" max="4096" value={maxTokens} onChange={event => setMaxTokens(event.target.value)}/></Control><Control label="Temperature"><input className={input} disabled={demoMode} type="number" min="0.01" max="5" step="0.1" value={temperature} onChange={event => setTemperature(event.target.value)}/></Control><Control label="Top-p"><input className={input} disabled={demoMode} type="number" min="0.01" max="1" step="0.05" value={topP} onChange={event => setTopP(event.target.value)}/></Control></div></div>
        <Control label="Seed (optional)"><input className={`${input} mt-3 max-w-56`} disabled={demoMode} type="number" min="0" value={seed} onChange={event => setSeed(event.target.value)} placeholder="Random"/></Control>
        <div className="mt-4 space-y-2">{prompts.map((prompt, index) => <div key={index} className="flex gap-2"><textarea aria-label={`Prompt ${index + 1}`} className={`${input} min-h-20 flex-1 resize-y font-sans`} value={prompt} disabled={demoMode || submitting} onChange={event => setPrompts(previous => previous.map((item, i) => i === index ? event.target.value : item))}/><button type="button" disabled={demoMode || prompts.length <= 1 || submitting} onClick={() => setPrompts(previous => previous.filter((_, i) => i !== index))} className="self-start rounded border border-zinc-800 px-2 py-2 text-xs text-zinc-500 disabled:opacity-40">Remove</button></div>)}</div>
        <div className="mt-3 flex flex-wrap gap-2"><button type="button" disabled={demoMode || prompts.length >= 16 || submitting || connection !== 'connected' || !modelId} onClick={() => setPrompts(previous => [...previous, ''])} className="rounded border border-zinc-700 px-3 py-2 text-xs text-zinc-300 disabled:opacity-40">Add prompt</button><button type="button" disabled={demoMode || submitting || connection !== 'connected' || !modelId} onClick={() => void submitPrompts()} className="inline-flex items-center gap-2 rounded bg-violet-500 px-3 py-2 text-xs font-medium text-white disabled:opacity-50"><Play size={13}/>{submitting ? 'Submitting…' : `Submit ${prompts.filter(prompt => prompt.trim()).length} requests`}</button></div>
        {playgroundError && <p role="alert" className="mt-3 text-xs text-red-300">{playgroundError}</p>}
        {playgroundIds.length > 0 && <div className="mt-5 space-y-3 border-t border-zinc-800 pt-4"><div className="flex justify-between text-xs text-zinc-400"><span>Submitted outputs</span><span>{playgroundIds.length} requests · {playgroundFinished.length} finished</span></div><div className="grid gap-2 sm:grid-cols-3"><SmallStat label="Completed" value={`${playgroundCompleted.length} / ${playgroundIds.length}`}/><SmallStat label="Generated tokens" value={String(playgroundTokens)}/><SmallStat label="Median latency" value={playgroundLatency.length ? seconds(quantile(playgroundLatency, .5)) : 'Unavailable'}/></div>{playgroundIds.map((id, index) => { const request = playgroundRequests[id]; return <div key={id} className="rounded border border-zinc-800 bg-zinc-950/50 p-3"><div className="flex justify-between gap-3 text-xs"><span className="text-zinc-400">Prompt {index + 1} · {id.slice(0, 10)}</span><span className="text-violet-300">{request?.state || 'Loading'}</span></div><p className="mt-2 whitespace-pre-wrap break-words text-sm text-zinc-200">{request?.generated_text || (request?.state === 'Completed' ? 'No visible decoded output.' : 'Waiting for generated tokens…')}</p>{request?.error && <p className="mt-2 text-xs text-red-300">{request.error}</p>}</div> })}</div>}
      </Panel>
      <Panel title="Copyable local API examples" description="These calls target the running local MemFlow API and use existing request-serving routes.">
        <Example title="Submit one request" code={`curl -X POST ${api.baseUrl}/api/requests \\\n+  -H 'Content-Type: application/json' \\\n+  -d '{"model_id":"${modelId || 'local:gpt2'}","prompt":"MemFlow is","max_new_tokens":32,"temperature":0.8,"top_p":0.95,"seed":42}'`} onCopy={() => void copy(`curl -X POST ${api.baseUrl}/api/requests \\\n+  -H 'Content-Type: application/json' \\\n+  -d '{"model_id":"${modelId || 'local:gpt2'}","prompt":"MemFlow is","max_new_tokens":32,"temperature":0.8,"top_p":0.95,"seed":42}'`)}/>
        <Example title="Inspect model allocations" code={`curl ${api.baseUrl}/api/model-management`} onCopy={() => void copy(`curl ${api.baseUrl}/api/model-management`)}/>
        <Example title="Read request queue" code={`curl '${api.baseUrl}/api/requests?limit=512'`} onCopy={() => void copy(`curl '${api.baseUrl}/api/requests?limit=512'`)}/>
        {copyMessage && <p role="status" className="mt-3 text-xs text-zinc-400">{copyMessage}</p>}
        {inspection && <div className="mt-5 border-t border-zinc-800 pt-4"><div className="mb-2 flex items-center justify-between"><h3 className="text-xs font-medium text-zinc-300">Request inspection · {inspection.request_id.slice(0, 12)}</h3><button type="button" onClick={() => setInspection(null)} className="text-xs text-zinc-500">Close</button></div><div className="space-y-2 text-xs"><SmallStat label="State" value={inspection.state}/><SmallStat label="Model" value={inspection.model_id}/><SmallStat label="Prompt tokens" value={String(inspection.input_token_count)}/><SmallStat label="Generated tokens" value={String(inspection.generated_tokens)}/><p className="text-zinc-500">Prompt</p><pre className="max-h-32 overflow-auto whitespace-pre-wrap break-words rounded bg-zinc-950 p-3 text-zinc-300">{inspection.prompt || 'Prompt unavailable.'}</pre><p className="text-zinc-500">Output</p><pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded bg-zinc-950 p-3 text-zinc-300">{inspection.generated_text || inspection.error || 'No output text is currently available.'}</pre><pre className="max-h-32 overflow-auto whitespace-pre-wrap rounded bg-zinc-950 p-3 text-[10px] text-zinc-500">{JSON.stringify(inspection.generation_parameters, null, 2)}</pre></div></div>}
        {inspectionError && <p role="alert" className="mt-3 text-xs text-red-300">{inspectionError}</p>}
      </Panel>
    </div>
  </div>
}

function Control({ label, children }: { label: string; children: React.ReactNode }) { return <label className="block text-xs text-zinc-500"><span className="mb-2 block">{label}</span>{children}</label> }
function SmallStat({ label, value }: { label: string; value: string }) { return <div className="flex items-center justify-between gap-3 rounded border border-zinc-800/70 bg-zinc-950/40 px-3 py-2"><span className="text-xs text-zinc-500">{label}</span><span className="mono text-right text-xs text-zinc-200">{value}</span></div> }
function LegendDot({ color, label }: { color: string; label: string }) { return <span className="inline-flex items-center gap-1.5"><i className={`h-2.5 w-2.5 rounded-sm ${color}`}/>{label}</span> }
function Example({ title, code, onCopy }: { title: string; code: string; onCopy: () => void }) { return <div className="mb-4"><div className="mb-2 flex items-center justify-between"><span className="text-xs text-zinc-400">{title}</span><button type="button" onClick={onCopy} className="inline-flex items-center gap-1 rounded border border-zinc-700 px-2 py-1 text-[11px] text-zinc-300"><Copy size={12}/>Copy</button></div><pre className="overflow-x-auto rounded border border-zinc-800 bg-zinc-950 p-3 text-[11px] leading-5 text-zinc-300">{code}</pre></div> }
