import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, Download, RefreshCw, Upload } from 'lucide-react'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { Panel, EmptyState } from './components/ui'
import { api } from './lib/api'
import { useDemoStore } from './store/useDemoStore'
import { comparisonWarnings, exportSelectedCsv, exportSelectedJson, importBenchmarkFile, normalizeDatasets } from './lib/benchmarkAnalytics'
import type { AnalyticsRun } from './lib/benchmarkAnalytics'
import type { BenchmarkDataset, BenchmarksResponse } from './types/api'

type FilterKey = 'source' | 'model' | 'device' | 'budget' | 'sequenceLength' | 'policy' | 'precision' | 'workload' | 'prefetch' | 'budgetMode'
type Filters = Record<FilterKey, string>
const emptyFilters: Filters = { source: '', model: '', device: '', budget: '', sequenceLength: '', policy: '', precision: '', workload: '', prefetch: '', budgetMode: '' }
const missing = '__missing__'
const bytes = (value: number | null | undefined) => value == null ? 'Unavailable' : value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(2)} MiB` : `${(value / 1024).toFixed(2)} KiB`
const ms = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(value * 1000).toFixed(3)} ms`
const ratio = (value: number | null | undefined) => value == null ? 'Unavailable' : `${(value * 100).toFixed(1)}%`
const measured = (value: number | null | undefined, digits = 1) => value == null ? 'Unavailable' : value.toFixed(digits)
const shortSource = (value: string) => value === 'benchmark-results-after' ? 'After' : value === 'benchmark-results' ? 'Baseline' : value
const runSource = (run: AnalyticsRun) => String(run.raw.version || run.dataset.metadata?.version || shortSource(run.dataset.source))
const date = (value: string | null | undefined) => value ? new Date(value).toLocaleString() : 'Not recorded'
const runLabel = (run: AnalyticsRun) => `${runSource(run)} · ${(run.policy || 'unspecified').toUpperCase()}${run.prefetch == null ? '' : run.prefetch ? ' · PF on' : ' · PF off'} · ${run.budget == null ? '?' : Math.round(run.budget / 1024)} KiB${run.precision ? ` · ${run.precision}` : ''}`
const filterValue = (run: AnalyticsRun, key: FilterKey) => {
  if (key === 'source') return run.dataset.source
  if (key === 'prefetch') return run.prefetch == null ? missing : run.prefetch ? 'on' : 'off'
  const value = run[key]
  return value == null ? missing : String(value)
}
const filterLabels: Record<FilterKey, string> = { source: 'Artifact source', model: 'Model', device: 'Device', budget: 'Budget', sequenceLength: 'Sequence length', policy: 'Policy', precision: 'Precision', workload: 'Workload', prefetch: 'Prefetch / scheduler', budgetMode: 'Budget mode' }

function download(name: string, data: string, type: string) {
  const url = URL.createObjectURL(new Blob([data], { type }))
  const link = document.createElement('a'); link.href = url; link.download = name; link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function BenchmarksPage() {
  const mode = useDemoStore(state => state.mode)
  const [response, setResponse] = useState<BenchmarksResponse | null>(null)
  const [imports, setImports] = useState<BenchmarkDataset[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [filters, setFilters] = useState<Filters>(emptyFilters)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [kvRunId, setKvRunId] = useState('')
  const [throughputUnit, setThroughputUnit] = useState<'inference' | 'tokens'>('inference')
  const fileInput = useRef<HTMLInputElement>(null)

  const refresh = async (initial = false) => {
    setLoading(true); setError('')
    try {
      const next = mode === 'demo'
        ? await fetch('/demo/benchmarks.v1.json').then(async response => { if (!response.ok) throw new Error(`Recorded benchmark bundle returned HTTP ${response.status}`); return response.json() as Promise<BenchmarksResponse> })
        : await api.benchmarks()
      setResponse(next)
      if (initial && next.datasets?.length) {
        const preferred = next.datasets.filter(item => item.source === 'benchmark-results-after')
        const source = preferred.length ? 'benchmark-results-after' : next.datasets[0].source
        const budgets = (preferred.length ? preferred : next.datasets).flatMap(item => item.results.map(row => typeof row.budget_bytes === 'number' ? row.budget_bytes : null)).filter((value): value is number => value != null)
        setFilters(current => ({ ...current, source, workload: 'sequential', budget: budgets.length ? String(Math.min(...budgets)) : '' }))
      }
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Unable to load benchmark results.') }
    finally { setLoading(false) }
  }
  useEffect(() => { void refresh(true) }, [mode])

  const datasets = useMemo(() => [...(response?.datasets || []), ...imports], [response, imports])
  const allRuns = useMemo(() => normalizeDatasets(datasets), [datasets])
  const filtered = useMemo(() => allRuns.filter(run => (Object.keys(filters) as FilterKey[]).every(key => !filters[key] || filterValue(run, key) === filters[key])), [allRuns, filters])
  const selectedRuns = selected.size ? filtered.filter(run => selected.has(run.id)) : filtered
  const validRuns = selectedRuns.filter(run => !run.error)
  const warnings = useMemo(() => comparisonWarnings(validRuns), [validRuns])
  const kvRuns = validRuns.filter(run => run.kvHistory.length)
  const activeKvRun = kvRuns.find(run => run.id === kvRunId) || kvRuns[0]
  const activeDatasets = [...new Map(selectedRuns.map(run => [run.dataset.id, run.dataset])).values()]
  const scatterUnit = validRuns.some(run => run.throughput != null) ? throughputUnit : 'tokens'

  const setFilter = (key: FilterKey, value: string) => { setFilters(previous => ({ ...previous, [key]: value })); setSelected(new Set()) }
  const toggle = (id: string) => setSelected(previous => { const next = new Set(previous); if (next.has(id)) next.delete(id); else next.add(id); return next })
  const selectMatched = () => {
    const reference = filtered.find(run => !run.error)
    if (!reference) return
    const matching = filtered.filter(run => !run.error && [run.model, run.device, run.workload, run.batch, run.sequenceLength, run.precision, run.seed, run.warmups, run.repeats, JSON.stringify(run.dataset.environment)]
      .every((value, index) => value === [reference.model, reference.device, reference.workload, reference.batch, reference.sequenceLength, reference.precision, reference.seed, reference.warmups, reference.repeats, JSON.stringify(reference.dataset.environment)][index]))
    setSelected(new Set(matching.map(run => run.id)))
  }
  const importFile = async (file?: File) => {
    if (!file) return
    setError(''); setNotice('')
    try {
      const incoming = importBenchmarkFile(await file.text(), file)
      const existing = new Set(datasets.map(item => item.id))
      const unique = incoming.filter(item => !existing.has(item.id) && !datasets.some(current =>
        JSON.stringify(current.results) === JSON.stringify(item.results) &&
        JSON.stringify(current.environment) === JSON.stringify(item.environment)))
      if (!unique.length) throw new Error('This file has already been imported.')
      setImports(previous => [...previous, ...unique])
      setFilters(emptyFilters); setSelected(new Set())
      setNotice(`Imported ${unique.length} historical dataset${unique.length === 1 ? '' : 's'} in this browser session. Nothing was uploaded.`)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Unable to import benchmark file.') }
    if (fileInput.current) fileInput.current.value = ''
  }

  return <div className="mx-auto max-w-[1800px] space-y-5 p-5 sm:p-8">
    <div className="flex flex-wrap items-start justify-between gap-4"><div><p className="text-xs font-medium uppercase tracking-[0.18em] text-violet-400">Measured experiments</p><h1 className="mt-2 text-2xl font-semibold tracking-tight">Benchmarks</h1><p className="mt-2 max-w-3xl text-sm text-zinc-500">{mode === 'demo' ? 'Actual measured v0.3.0 benchmark artifacts bundled for offline viewing.' : 'Analyze recorded runs by their actual conditions. Import historical JSON or CSV locally; this page never launches a workload.'}</p></div><div className="flex flex-wrap gap-2"><Button icon={RefreshCw} label="Reload local artifacts" onClick={() => void refresh()} /><Button icon={Upload} label="Import JSON / CSV" onClick={() => fileInput.current?.click()} /><input ref={fileInput} type="file" accept=".json,.csv,application/json,text/csv" className="hidden" onChange={event => void importFile(event.target.files?.[0])} /><Button icon={Download} label="Export JSON" disabled={!selectedRuns.length} onClick={() => download('memflow-selected-benchmarks.json', exportSelectedJson(selectedRuns), 'application/json')} /><Button icon={Download} label="Export CSV" disabled={!selectedRuns.length} onClick={() => download('memflow-selected-benchmarks.csv', exportSelectedCsv(selectedRuns), 'text/csv')} /></div></div>
    {error && <p role="alert" className="rounded-md border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">{error}</p>}{notice && <p role="status" className="text-xs text-emerald-400">{notice}</p>}
    <ServingWorkloadBenchmarks datasets={datasets}/>
    {!datasets.length ? <Panel title="Benchmark artifacts">{loading ? <EmptyState title="Loading results" description="Reading local benchmark files through the API." loading /> : <EmptyState title="No benchmark data available" description={response?.reason || 'Run the existing CLI benchmark suite or import a valid historical results.json or results.csv file.'} />}</Panel> : <>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-6"><Coverage label="Standard PyTorch" count={allRuns.filter(run => run.policy === 'standard').length} /><Coverage label="FIFO / LRU / LFU" count={allRuns.filter(run => ['fifo', 'lru', 'lfu'].includes(run.policy || '')).length} /><Coverage label="Adaptive" count={allRuns.filter(run => run.policy === 'adaptive').length} /><Coverage label="Predictive + prefetch" count={allRuns.filter(run => run.predictive === true).length} /><Coverage label="Dynamic budget" count={allRuns.filter(run => run.budgetMode?.toLowerCase() === 'dynamic').length} /><Coverage label="Quantized runs" count={allRuns.filter(run => run.precision && !run.precision.toLowerCase().includes('fp32')).length} /></div>
      <Panel title="Run filters" description={`${allRuns.length} recorded rows across ${datasets.length} datasets. Missing fields stay unspecified.`}><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">{(Object.keys(filters) as FilterKey[]).map(key => <FilterSelect key={key} name={key} value={filters[key]} runs={allRuns} onChange={value => setFilter(key, value)} />)}</div><div className="mt-4 flex flex-wrap items-center gap-3 text-xs"><span className="text-zinc-500">{filtered.length} filtered · {selected.size ? selectedRuns.length + ' selected' : 'all filtered shown'}</span><button type="button" onClick={() => { setFilters(emptyFilters); setSelected(new Set()) }} className="text-violet-400 hover:underline">Clear filters</button><button type="button" disabled={!filtered.length} onClick={() => setSelected(new Set(filtered.map(run => run.id)))} className="text-violet-400 disabled:opacity-40 hover:underline">Select visible</button><button type="button" disabled={!filtered.length} onClick={selectMatched} className="text-violet-400 disabled:opacity-40 hover:underline">Select matching conditions</button><button type="button" onClick={() => setSelected(new Set())} className="text-zinc-500 hover:underline">Clear selection</button></div></Panel>
      {filtered.length === 0 ? <Panel title="No matching runs"><EmptyState title="No runs match these filters" description="Broaden the filters or import a compatible historical result file." /></Panel> : <>
        <Panel title="Comparability" description="Charts show the explicit selection, or all filtered rows when nothing is selected.">{warnings.length ? <div className="space-y-2">{warnings.map(warning => <p key={warning} className="flex items-start gap-2 text-xs leading-5 text-amber-300"><AlertTriangle size={14} className="mt-0.5 shrink-0" />{warning}</p>)}</div> : <p className="text-xs text-emerald-400">Recorded comparison conditions match for the selected rows. Policy and prefetch can differ by design.</p>}</Panel>
        <Panel title="Recorded runs" description="Select rows to constrain every chart and export. A failed run is listed but excluded from charts."><div className="max-h-[450px] overflow-auto"><table className="w-full min-w-[1700px] text-left text-xs"><thead className="sticky top-0 bg-[#111113] text-zinc-500"><tr className="border-b border-zinc-800"><th className="p-2">Use</th><th className="p-2">Source</th><th className="p-2">Model / device</th><th className="p-2">Policy / prefetch</th><th className="p-2">Budget</th><th className="p-2">Precision</th><th className="p-2">Peak RSS</th><th className="p-2">Managed peak</th><th className="p-2">Device peak</th><th className="p-2">Inference/s</th><th className="p-2">Latency</th><th className="p-2">End-to-end</th><th className="p-2">Latency σ</th><th className="p-2">TTFT</th><th className="p-2">Hit rate</th><th className="p-2">I/O wait</th><th className="p-2">Scheduler</th><th className="p-2">Token match</th></tr></thead><tbody>{filtered.map(run => <tr key={run.id} className="border-b border-zinc-800/60 text-zinc-400"><td className="p-2"><input type="checkbox" aria-label={`Select ${runLabel(run)}`} checked={selected.has(run.id)} onChange={() => toggle(run.id)} className="accent-violet-500" /></td><td className="p-2 text-zinc-500">{runSource(run)}</td><td className="p-2">{run.model || 'Unspecified'} / {run.device || 'Unspecified'}{run.deviceInferred ? '†' : ''}</td><td className="p-2 text-zinc-200">{run.policy?.toUpperCase() || 'Unspecified'}{run.prefetch == null ? '' : run.prefetch ? ' / on' : ' / off'}</td><td className="mono p-2">{bytes(run.budget)}</td><td className="p-2">{run.precision || 'Unspecified'}{run.precisionInferred ? '†' : ''}</td><td className="mono p-2">{bytes(run.rss)}</td><td className="mono p-2">{bytes(run.managed)}</td><td className="mono p-2">{bytes(run.deviceMemory)}</td><td className="mono p-2">{measured(run.throughput, 0)}</td><td className="mono p-2">{run.error ? `Error: ${run.error}` : ms(run.latency)}</td><td className="mono p-2">{ms(run.endToEndLatency)}</td><td className="mono p-2">{ms(run.latencyStddev)}</td><td className="mono p-2">{ms(run.firstToken)}</td><td className="mono p-2">{ratio(run.hitRate)}</td><td className="mono p-2">{ms(run.ioWait)}</td><td className="mono p-2">{ms(run.schedulingOverhead)}</td><td className="mono p-2">{run.outputAgreement == null ? 'Unavailable' : `${(run.outputAgreement * 100).toFixed(1)}%`}{run.outputMismatches == null ? '' : ` · ${run.outputMismatches} diff`}</td></tr>)}</tbody></table></div><p className="mt-3 text-xs leading-5 text-zinc-500">Peak device allocation is only available from backends that expose it; MPS allocator bytes overlap process RSS on unified-memory Macs. End-to-end includes model load plus mean generation time. Output match compares greedy token IDs to the matched standard-PyTorch row and does not measure language quality.</p></Panel>
        <div className="grid gap-5 xl:grid-cols-2"><MetricBars title="Peak process RSS" description="Sampled whole-process resident memory." runs={validRuns} read={run => run.rss} format={bytes} color="#8b5cf6" /><MetricBars title="Peak managed cache" description="Resident managed weights and KV blocks; standard PyTorch is not managed by MemFlow." runs={validRuns} read={run => run.managed} format={bytes} color="#34d399" /><MetricBars title="Peak device allocation" description="MPS allocator measurement where exposed. CPU has no separate device pool." runs={validRuns} read={run => run.deviceMemory} format={bytes} color="#f59e0b" /><MetricBars title="System available memory" description="psutil system-available memory sampled at run completion." runs={validRuns} read={run => run.systemAvailableMemory} format={bytes} color="#34d399" /><MetricBars title="Device recommended maximum" description="Backend-provided recommended allocation limit, where available; not a free-memory reading." runs={validRuns} read={run => run.deviceRecommendedMax} format={bytes} color="#a78bfa" /><MetricBars title="Inference throughput" description="Completed inferences per second; not tokens per second." runs={validRuns} read={run => run.throughput} format={value => `${measured(value, 1)} infer/s`} color="#a78bfa" /><MetricBars title="Inference latency" description="Warm-cache per-inference mean." runs={validRuns} read={run => run.latency} format={ms} color="#fbbf24" /><MetricBars title="End-to-end latency" description="Mean generation time plus model load time." runs={validRuns} read={run => run.endToEndLatency} format={ms} color="#f59e0b" /><MetricBars title="Cache hit rate" description="Weight-cache accesses; unavailable for standard PyTorch." runs={validRuns} read={run => run.hitRate} format={ratio} color="#34d399" /><MetricBars title="I/O waiting time" description="Recorded prefetch waiting counter, not total physical disk I/O." runs={validRuns} read={run => run.ioWait} format={ms} color="#f59e0b" /><MetricBars title="Scheduling overhead" description="Observed scheduler decision time; not disk transfer time." runs={validRuns} read={run => run.schedulingOverhead} format={ms} color="#8b5cf6" /><MetricBars title="Time to first token" description="Measured during generation, excluding model initialization." runs={validRuns} read={run => run.firstToken} format={ms} color="#8b5cf6" /><MetricBars title="Token throughput" description="Tokens per second, separate from inference/s." runs={validRuns} read={run => run.tokensPerSecond} format={value => `${measured(value, 2)} tok/s`} color="#a78bfa" /><MetricBars title="Greedy token agreement" description="Exact generated-token agreement with the matched standard PyTorch output." runs={validRuns} read={run => run.outputAgreement} format={ratio} color="#34d399" /></div>
        <div className="flex items-center gap-3 text-xs text-zinc-500"><span>Scatter throughput unit</span><select className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-300" value={scatterUnit} onChange={event => setThroughputUnit(event.target.value as 'inference' | 'tokens')}><option value="inference" disabled={!validRuns.some(run => run.throughput != null)}>Inferences / second</option><option value="tokens" disabled={!validRuns.some(run => run.tokensPerSecond != null)}>Tokens / second</option></select></div>
        <div className="grid gap-5 xl:grid-cols-2"><MemoryScatter title="Process RSS vs throughput" runs={validRuns} read={run => run.rss} unit={scatterUnit} /><MemoryScatter title="Managed memory vs throughput" runs={validRuns} read={run => run.managed} unit={scatterUnit} /></div>
        <div className="grid gap-5 xl:grid-cols-2"><Panel title="KV-cache growth" description="Per-token samples from selected generation benchmark runs only." action={kvRuns.length ? <select className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs" value={activeKvRun?.id} onChange={event => setKvRunId(event.target.value)}>{kvRuns.map(run => <option key={run.id} value={run.id}>{runLabel(run)}</option>)}</select> : undefined}>{activeKvRun ? <ResponsiveContainer width="100%" height={260}><AreaChart data={activeKvRun.kvHistory}><CartesianGrid stroke="#27272a" strokeDasharray="3 3" /><XAxis dataKey="token" tick={{ fill: '#71717a', fontSize: 11 }} /><YAxis tickFormatter={value => bytes(Number(value))} tick={{ fill: '#71717a', fontSize: 11 }} /><Tooltip contentStyle={{ background: '#18181b', border: '1px solid #3f3f46' }} formatter={value => bytes(Number(value))} /><Legend /><Area name="Logical" dataKey="logical_bytes" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.1} connectNulls={false} /><Area name="Resident" dataKey="resident_bytes" stroke="#34d399" fill="none" connectNulls={false} /><Area name="Offloaded" dataKey="offloaded_bytes" stroke="#fbbf24" fill="none" connectNulls={false} /></AreaChart></ResponsiveContainer> : <EmptyState title="KV traces unavailable" description="The current Linear benchmark suite does not record KV-cache growth. Import a generation benchmark with per-token KV samples." />}</Panel><div className="space-y-5"><MetricBars title="Quantization compression ratio" description="Measured original bytes divided by compressed bytes, or an explicitly recorded ratio." runs={validRuns} read={run => run.compressionRatio} format={value => `${measured(value, 2)}×`} color="#a78bfa" /><MetricBars title="Quantization reconstruction error" description="Recorded tensor reconstruction error; this is not downstream model accuracy." runs={validRuns} read={run => run.reconstructionError} format={value => measured(value, 6)} color="#fbbf24" /></div></div>
        <div className="grid gap-5 xl:grid-cols-2"><MetricBars title="Model accuracy" description="Reported accuracy score; compare only when the dataset and score definition match." runs={validRuns} read={run => run.accuracy} format={value => measured(value, 4)} color="#34d399" /><MetricBars title="Model perplexity" description="Reported perplexity for language-model evaluation; lower may be better on the same dataset." runs={validRuns} read={run => run.perplexity} format={value => measured(value, 3)} color="#fbbf24" /></div>
        <Panel title="Hardware, software and provenance" description="Run date is shown only when recorded. File modification time is not treated as a benchmark run date."><div className="grid gap-3 lg:grid-cols-2">{activeDatasets.map(dataset => <ProvenanceCard key={dataset.id} dataset={dataset} runs={selectedRuns.filter(run => run.dataset.id === dataset.id)} />)}</div><p className="mt-4 text-xs leading-5 text-zinc-500">The bundled artifacts measure a tiny CPU Linear model with fixed budgets, FP32 defaults, and prefetch coupled to the scheduler. Dynamic-budget, GPT-2 token, KV, and quantization accuracy comparisons require their own recorded runs. No improvement is inferred from unmatched or missing data.</p></Panel>
      </>}
    </>}
  </div>
}

function ServingWorkloadBenchmarks({ datasets }: { datasets: BenchmarkDataset[] }) {
  const keys = {
    concurrency: ['concurrency', 'concurrent_requests', 'max_concurrent_sessions'],
    requestRate: ['requests_per_second', 'completion_rate_per_second', 'completions_per_second'],
    tokenRate: ['aggregate_tokens_per_second', 'tokens_per_second'],
    p50: ['p50_latency_seconds', 'latency_p50_seconds', 'p50_seconds', 'end_to_end_latency_p50_seconds'],
    p95: ['p95_latency_seconds', 'latency_p95_seconds', 'p95_seconds', 'end_to_end_latency_p95_seconds'],
    p99: ['p99_latency_seconds', 'latency_p99_seconds', 'p99_seconds', 'end_to_end_latency_p99_seconds'],
    queueWait: ['queue_wait_seconds', 'mean_queue_wait_seconds', 'queue_wait_mean_seconds'],
    ttft: ['time_to_first_token_seconds', 'ttft_seconds', 'time_to_first_token_p50_seconds'],
  }
  const read = (row: Record<string, unknown>, candidates: string[]) => {
    for (const key of candidates) if (typeof row[key] === 'number' && Number.isFinite(row[key])) return row[key] as number
    return null
  }
  const rows = datasets.flatMap(dataset => dataset.results.map((raw, index) => ({ dataset, raw, index }))
    .filter(({ raw }) => /serving|concurrent|request/i.test(String(raw.workload ?? raw.scenario ?? '')) ||
      Object.values(keys).some(candidates => read(raw, candidates) != null)))
  const multiModelRows = datasets.flatMap(dataset => dataset.results.map(raw => ({ dataset, raw }))
    .filter(({ raw }) => raw.case_id === 'multimodel-switch' && raw.status === 'measured'))
  const cell = (value: number | null, unit: string, scale = 1) => value == null ? 'Not recorded' : `${(value * scale).toFixed(3)}${unit}`
  const mean = (values: number[]) => values.length ? values.reduce((total, value) => total + value, 0) / values.length : null
  const sweep = rows.filter(({ raw }) => raw.status === 'measured' && String(raw.case_id || '').startsWith('continuous-fifo-c') && String(raw.case_id || '').endsWith('-repeated'))
  const throughputPoints = [...new Set(sweep.map(({ raw }) => read(raw, keys.concurrency)).filter((value): value is number => value != null))]
    .map(concurrency => ({ concurrency, tokensPerSecond: mean(sweep.filter(({ raw }) => read(raw, keys.concurrency) === concurrency).map(({ raw }) => read(raw, keys.tokenRate)).filter((value): value is number => value != null)) }))
    .filter(point => point.tokensPerSecond != null)
  const latencyPoints = rows.filter(({ raw }) => raw.status === 'measured')
    .map(({ raw }) => ({ requestsPerSecond: read(raw, keys.requestRate), p50LatencyMs: (read(raw, keys.p50) ?? 0) * 1000 }))
    .filter(point => point.requestsPerSecond != null && point.p50LatencyMs > 0)
  const multiMetric = (key: string) => mean(multiModelRows.map(({ raw }) => read(raw, [key])).filter((value): value is number => value != null))
  const quotaMap = multiModelRows[0]?.raw.global_model_quotas as Record<string, unknown> | undefined
  return <Panel title="Serving workload benchmarks" description="Only imported or bundled rows containing recorded serving fields appear. The page does not infer serving results from single-request benchmarks.">
    {!rows.length && !multiModelRows.length ? <EmptyState title="Serving benchmark data unavailable" description="No benchmark artifact records concurrent request rate, serving latency percentiles, queue wait, or TTFT. Add an artifact with these measured fields to visualize it here."/> : <>{rows.length > 0 && <><div className="mb-5 grid gap-4 xl:grid-cols-2"><div className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-3"><p className="mb-2 text-xs text-zinc-500">Repeated-prefix FIFO sweep · mean tokens/s by configured concurrency</p>{throughputPoints.length ? <ResponsiveContainer width="100%" height={210}><LineChart data={throughputPoints}><CartesianGrid stroke="#27272a" strokeDasharray="3 3"/><XAxis dataKey="concurrency" tick={{fill:'#71717a',fontSize:11}}/><YAxis tick={{fill:'#71717a',fontSize:11}}/><Tooltip contentStyle={{background:'#18181b',border:'1px solid #3f3f46'}}/><Line type="monotone" dataKey="tokensPerSecond" name="Tokens / s" stroke="#a78bfa" strokeWidth={2} dot/></LineChart></ResponsiveContainer> : <EmptyState title="Concurrency sweep unavailable" description="No repeated-prefix concurrency rows were recorded."/>}</div><div className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-3"><p className="mb-2 text-xs text-zinc-500">Recorded P50 latency versus request throughput</p>{latencyPoints.length ? <ResponsiveContainer width="100%" height={210}><ScatterChart><CartesianGrid stroke="#27272a" strokeDasharray="3 3"/><XAxis type="number" dataKey="requestsPerSecond" name="Requests / s" tick={{fill:'#71717a',fontSize:11}}/><YAxis type="number" dataKey="p50LatencyMs" name="P50 ms" tick={{fill:'#71717a',fontSize:11}}/><Tooltip cursor={{strokeDasharray:'3 3'}} contentStyle={{background:'#18181b',border:'1px solid #3f3f46'}}/><Scatter data={latencyPoints} fill="#34d399"/></ScatterChart></ResponsiveContainer> : <EmptyState title="Latency samples unavailable" description="No rows include both request rate and P50 latency."/>}</div></div><div className="max-h-80 overflow-auto"><table className="w-full min-w-[1050px] text-left text-xs"><thead className="sticky top-0 bg-[#111113] text-zinc-500"><tr><th className="pb-3">Artifact / workload</th><th className="pb-3">Concurrency</th><th className="pb-3">Completions/s</th><th className="pb-3">Tokens/s</th><th className="pb-3">P50</th><th className="pb-3">P95</th><th className="pb-3">P99</th><th className="pb-3">Queue wait</th><th className="pb-3">TTFT</th></tr></thead><tbody>{rows.slice(0, 300).map(({ dataset, raw, index }) => <tr key={`${dataset.id}-${index}`} className="border-t border-zinc-800/60 text-zinc-400"><td className="py-3">{dataset.id} · {String(raw.case_id ?? raw.workload ?? raw.scenario ?? 'serving row')}</td><td className="mono py-3">{read(raw, keys.concurrency) ?? 'Not recorded'}</td><td className="mono py-3">{cell(read(raw, keys.requestRate), ' /s')}</td><td className="mono py-3">{cell(read(raw, keys.tokenRate), ' tok/s')}</td><td className="mono py-3">{cell(read(raw, keys.p50), ' ms', 1000)}</td><td className="mono py-3">{cell(read(raw, keys.p95), ' ms', 1000)}</td><td className="mono py-3">{cell(read(raw, keys.p99), ' ms', 1000)}</td><td className="mono py-3">{cell(read(raw, keys.queueWait), ' ms', 1000)}</td><td className="mono py-3">{cell(read(raw, keys.ttft), ' ms', 1000)}</td></tr>)}</tbody></table>{rows.length > 300 && <p className="mt-2 text-xs text-zinc-500">Showing 300 of {rows.length} serving rows.</p>}</div></>}{multiModelRows.length > 0 && <div className="mt-4 rounded-lg border border-zinc-800 bg-zinc-950/60 p-4"><h3 className="text-sm font-medium text-zinc-200">Multi-model switching and global allocation</h3><p className="mt-1 text-xs text-zinc-500">Mean across {multiModelRows.length} measured switch repetitions</p><div className="mt-3 grid gap-3 sm:grid-cols-2 xl:grid-cols-4"><div><p className="text-[10px] uppercase text-zinc-500">Cold second-model switch</p><p className="mono mt-1 text-sm">{cell(multiMetric('cold_second_model_switch_latency_seconds'), ' ms', 1000)}</p></div><div><p className="text-[10px] uppercase text-zinc-500">Warm switch back</p><p className="mono mt-1 text-sm">{cell(multiMetric('warm_switch_back_latency_seconds'), ' ms', 1000)}</p></div><div><p className="text-[10px] uppercase text-zinc-500">Global quota allocated</p><p className="mono mt-1 text-sm">{cell(multiMetric('global_memory_allocated_bytes') == null ? null : (multiMetric('global_memory_allocated_bytes') as number) / 1024 ** 2, ' MiB')}</p></div><div><p className="text-[10px] uppercase text-zinc-500">Managed use after requests</p><p className="mono mt-1 text-sm">{cell(multiMetric('managed_memory_usage_bytes') == null ? null : (multiMetric('managed_memory_usage_bytes') as number) / 1024 ** 2, ' MiB')}</p></div></div>{quotaMap && <p className="mt-3 text-xs text-zinc-500">Per-model quotas: {Object.entries(quotaMap).map(([model, quota]) => `${model} ${typeof quota === 'number' ? (quota / 1024 ** 2).toFixed(0) + ' MiB' : 'Unavailable'}`).join(' · ')}</p>}</div>}</>}
  </Panel>
}

function Button({ icon: Icon, label, onClick, disabled = false }: { icon: typeof Download; label: string; onClick: () => void; disabled?: boolean }) { return <button type="button" disabled={disabled} onClick={onClick} className="inline-flex items-center gap-2 rounded-md border border-zinc-700 bg-[#111113] px-3 py-2 text-xs text-zinc-300 hover:border-violet-500 disabled:cursor-not-allowed disabled:opacity-40"><Icon size={14}/>{label}</button> }
function Coverage({ label, count }: { label: string; count: number }) { return <div className="rounded-md border border-zinc-800 bg-[#111113] p-4"><p className="text-[10px] uppercase tracking-wider text-zinc-500">{label}</p><p className={`mono mt-2 text-lg ${count ? 'text-zinc-100' : 'text-zinc-600'}`}>{count ? `${count} runs` : 'Unavailable'}</p></div> }
function ProvenanceCard({ dataset, runs }: { dataset: BenchmarkDataset; runs: AnalyticsRun[] }) {
  const values = (read: (run: AnalyticsRun) => unknown) => [...new Set(runs.map(run => read(run) == null ? 'Unspecified' : String(read(run))))].join(', ')
  return <div className="rounded-md border border-zinc-800 bg-zinc-950 p-4 text-xs">
    <h3 className="mono break-all text-zinc-200">{dataset.id}</h3>
    <p className="mt-2 text-zinc-500">Format: {dataset.format} · Run date: {date(dataset.run_date)}</p>
    <p className="mt-1 text-zinc-500">Artifact modified: {date(dataset.artifact_modified_at)}</p>
    <p className="mt-1 text-zinc-500">Version: {String(dataset.metadata?.version ?? dataset.metadata?.memflow_version ?? 'Not recorded')}</p>
    <div className="mt-3 grid grid-cols-2 gap-2 border-t border-zinc-800 pt-3 text-zinc-400">
      <span>Model: {values(run => run.model)}</span><span>Device: {values(run => run.device)}</span>
      <span>Workload: {values(run => run.workload)}</span><span>Batch: {values(run => run.batch)}</span>
      <span>Seed: {values(run => run.seed)}</span><span>Warm-ups: {values(run => run.warmups)}</span>
      <span>Measured repeats: {values(run => run.repeats)}</span><span>Sequence length: {values(run => run.sequenceLength)}</span>
      <span>Prefetch depth: {values(run => run.raw.prefetch_depth)}</span><span>Budget mode: {values(run => run.budgetMode)}</span>
    </div>
    <div className="mt-3 grid grid-cols-2 gap-1 border-t border-zinc-800 pt-3">{Object.entries(dataset.environment || {}).map(([key, value]) => <div key={key} className="break-words text-zinc-500"><span className="text-zinc-600">{key}: </span>{String(value)}</div>)}{!dataset.environment && <p className="text-amber-300">Environment not recorded.</p>}</div>
  </div>
}
function FilterSelect({ name, value, runs, onChange }: { name: FilterKey; value: string; runs: AnalyticsRun[]; onChange: (value: string) => void }) { const values = [...new Set(runs.map(run => filterValue(run, name)))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })); return <label className="block text-xs text-zinc-500">{filterLabels[name]}<select className="control mt-2" value={value} onChange={event => onChange(event.target.value)}><option value="">All</option>{values.map(item => <option key={item} value={item}>{item === missing ? 'Unspecified' : name === 'budget' ? bytes(Number(item)) : item}</option>)}</select></label> }
function MetricBars({ title, description, runs, read, format, color }: { title: string; description: string; runs: AnalyticsRun[]; read: (run: AnalyticsRun) => number | null; format: (value: number) => string; color: string }) { const values = runs.map(run => ({ id: run.id, label: runLabel(run), value: read(run) })).filter((item): item is { id: string; label: string; value: number } => item.value != null && Number.isFinite(item.value)); const shown = values.slice(0, 40); return <Panel title={title} description={description}>{!values.length ? <EmptyState title="Measurement unavailable" description="None of the selected runs recorded this metric." /> : <><div className="max-h-[700px] overflow-y-auto"><ResponsiveContainer width="100%" height={Math.max(220, shown.length * 30)}><BarChart data={shown} layout="vertical" margin={{ left: 8, right: 28 }}><CartesianGrid stroke="#27272a" strokeDasharray="3 3" horizontal={false} /><XAxis type="number" tick={{ fill: '#71717a', fontSize: 10 }} tickFormatter={value => format(Number(value))} /><YAxis type="category" dataKey="label" width={120} tick={{ fill: '#a1a1aa', fontSize: 10 }} tickFormatter={value => String(value).slice(0, 19)} /><Tooltip contentStyle={{ background: '#18181b', border: '1px solid #3f3f46' }} formatter={value => format(Number(value))} /><Bar dataKey="value" fill={color} radius={[0, 3, 3, 0]} isAnimationActive={false} /></BarChart></ResponsiveContainer></div>{values.length > shown.length && <p className="mt-2 text-xs text-zinc-500">Showing first {shown.length} of {values.length} measured runs. Filter to narrow the chart.</p>}</>}</Panel> }
function MemoryScatter({ title, runs, read, unit }: { title: string; runs: AnalyticsRun[]; read: (run: AnalyticsRun) => number | null; unit: 'inference' | 'tokens' }) {
  const output = (run: AnalyticsRun) => unit === 'inference' ? run.throughput : run.tokensPerSecond
  const data = runs.filter(run => read(run) != null && output(run) != null).map(run => ({ x: read(run)! / 1024 ** 2, y: output(run)!, label: runLabel(run) }))
  const suffix = unit === 'inference' ? 'infer/s' : 'tok/s'
  return <Panel title={title} description={`Each point is a recorded run. X = MiB; Y = ${suffix}.`}>{!data.length ? <EmptyState title="Comparable measurements unavailable" description="Select runs containing both this memory metric and the chosen throughput metric." /> : <ResponsiveContainer width="100%" height={280}><ScatterChart margin={{ top: 12, right: 24, bottom: 12, left: 12 }}><CartesianGrid stroke="#27272a" strokeDasharray="3 3" /><XAxis type="number" dataKey="x" name="Memory" unit=" MiB" tick={{ fill: '#71717a', fontSize: 11 }} domain={['auto', 'auto']} /><YAxis type="number" dataKey="y" name="Throughput" unit="/s" tick={{ fill: '#71717a', fontSize: 11 }} domain={['auto', 'auto']} /><Tooltip cursor={{ strokeDasharray: '3 3' }} content={({ active, payload }) => active && payload?.length ? <div className="rounded border border-zinc-700 bg-zinc-900 p-2 text-xs text-zinc-200"><p>{String(payload[0]?.payload?.label)}</p><p>{Number(payload[0]?.payload?.x).toFixed(2)} MiB · {Number(payload[0]?.payload?.y).toFixed(1)} {suffix}</p></div> : null} /><Scatter data={data} fill="#8b5cf6" fillOpacity={0.7} isAnimationActive={false}>{data.map((point, index) => <Cell key={`${point.label}-${index}`} fill={index % 2 ? '#a78bfa' : '#34d399'} />)}</Scatter></ScatterChart></ResponsiveContainer>}</Panel>
}
