import type { BenchmarkDataset } from '../types/api'

export type BenchmarkRow = Record<string, unknown>
export interface KVPoint { token: number; logical_bytes: number | null; resident_bytes: number | null; offloaded_bytes: number | null }
export interface AnalyticsRun {
  id: string; dataset: BenchmarkDataset; raw: BenchmarkRow
  model: string | null; device: string | null; deviceInferred: boolean
  policy: string | null; precision: string | null; precisionInferred: boolean
  budgetMode: string | null; budgetModeInferred: boolean
  budget: number | null; sequenceLength: number | null; batch: number | null
  workload: string | null; seed: number | null; warmups: number | null; repeats: number | null
  prefetch: boolean | null; predictive: boolean | null; error: string | null
  rss: number | null; managed: number | null; throughput: number | null; tokensPerSecond: number | null
  latency: number | null; latencyStddev: number | null; coldLatency: number | null
  firstToken: number | null; hitRate: number | null; ioWait: number | null
  endToEndLatency: number | null; schedulingOverhead: number | null
  outputAgreement: number | null; outputMismatches: number | null; deviceMemory: number | null
  deviceRecommendedMax: number | null; systemAvailableMemory: number | null
  compressionRatio: number | null; reconstructionError: number | null
  accuracy: number | null; perplexity: number | null; kvHistory: KVPoint[]
}

const record = (value: unknown): value is BenchmarkRow => value != null && typeof value === 'object' && !Array.isArray(value)
const first = (row: BenchmarkRow, ...keys: string[]) => keys.map(key => row[key]).find(value => value !== null && value !== undefined && value !== '')
const label = (value: unknown) => typeof value === 'string' || typeof value === 'number' ? String(value) : null
const measured = (value: unknown): number | null => {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null
  if (typeof value === 'string' && value.trim() && Number.isFinite(Number(value))) return Number(value)
  return null
}
const number = (row: BenchmarkRow, ...keys: string[]) => measured(first(row, ...keys))
const bool = (value: unknown): boolean | null => value === true || value === 'true' ? true : value === false || value === 'false' ? false : null

function kvPoints(value: unknown): KVPoint[] {
  if (!Array.isArray(value)) return []
  return value.slice(-512).filter(record).map(item => ({
    token: number(item, 'token', 'token_index') ?? NaN,
    logical_bytes: number(item, 'logical_bytes', 'kv_logical_bytes'),
    resident_bytes: number(item, 'resident_bytes', 'kv_resident_bytes'),
    offloaded_bytes: number(item, 'offloaded_bytes', 'kv_offloaded_bytes'),
  })).filter(item => Number.isFinite(item.token) && [item.logical_bytes, item.resident_bytes, item.offloaded_bytes].some(value => value != null))
}

export function normalizeDatasets(datasets: BenchmarkDataset[]): AnalyticsRun[] {
  return datasets.flatMap(dataset => dataset.results.map((raw, index) => {
    const official = dataset.id.startsWith('benchmark-results-after/') || dataset.id.startsWith('benchmark-results/')
    const policy = label(first(raw, 'policy', 'eviction_policy'))?.toLowerCase() ?? null
    const standard = policy === 'standard'
    const explicitDevice = label(first(raw, 'device', 'execution_device', 'hardware_device')) || label(dataset.metadata?.device)
    const explicitPrecision = label(first(raw, 'precision', 'quantization', 'storage_dtype')) || label(dataset.metadata?.precision)
    const explicitBudgetMode = label(first(raw, 'budget_mode', 'memory_budget_mode')) || label(dataset.metadata?.budget_mode)
    const samples = Array.isArray(raw.latency_samples_seconds) ? raw.latency_samples_seconds.map(measured).filter((value): value is number => value != null) : []
    const sampleMean = samples.length ? samples.reduce((sum, value) => sum + value, 0) / samples.length : null
    const sampleStddev = samples.length > 1 && sampleMean != null
      ? Math.sqrt(samples.reduce((sum, value) => sum + (value - sampleMean) ** 2, 0) / samples.length) : null
    const observedStddev = number(raw, 'latency_stddev_seconds')
    const useReportedStddev = observedStddev != null && (number(raw, 'latency_sample_count', 'run_count') ?? (official && standard ? number(raw, 'repeats') : null) ?? 0) > 1
    const originalBytes = number(raw, 'original_bytes')
    const compressedBytes = number(raw, 'compressed_bytes')
    return {
      id: `${dataset.id}#${index}`, dataset, raw,
      model: label(first(raw, 'model', 'model_id', 'model_size')),
      device: explicitDevice || (official ? 'cpu' : null), deviceInferred: !explicitDevice && official,
      policy, precision: explicitPrecision || (official ? 'fp32' : null), precisionInferred: !explicitPrecision && official,
      budgetMode: explicitBudgetMode || (official ? 'fixed' : null), budgetModeInferred: !explicitBudgetMode && official,
      budget: number(raw, 'budget_bytes', 'memory_budget_bytes'), sequenceLength: number(raw, 'sequence_length'),
      batch: number(raw, 'batch_size'), workload: label(raw.workload), seed: number(raw, 'seed'),
      warmups: number(raw, 'warmups'), repeats: number(raw, 'repeats'),
      prefetch: standard ? null : bool(raw.prefetch), predictive: standard ? null : bool(raw.predictive_scheduling) ?? (official ? bool(raw.prefetch) : null),
      error: label(raw.error),
      rss: number(raw, 'peak_rss_bytes'), managed: standard ? null : number(raw, 'managed_peak_bytes'),
      throughput: number(raw, 'throughput_per_second'), tokensPerSecond: number(raw, 'tokens_per_second'),
      latency: number(raw, 'latency_seconds'), latencyStddev: sampleStddev ?? (useReportedStddev ? observedStddev : null),
      endToEndLatency: number(raw, 'end_to_end_latency_seconds'),
      schedulingOverhead: number(raw, 'scheduling_overhead_seconds'),
      outputAgreement: number(raw, 'output_token_agreement'),
      outputMismatches: number(raw, 'output_token_mismatches'),
      deviceMemory: number(raw, 'device_peak_allocated_bytes'),
      deviceRecommendedMax: number(raw, 'device_recommended_max_bytes'),
      systemAvailableMemory: number(raw, 'system_available_bytes'),
      coldLatency: number(raw, 'cold_latency_seconds'), firstToken: number(raw, 'time_to_first_token', 'time_to_first_token_seconds'),
      hitRate: standard ? null : number(raw, 'cache_hit_rate'), ioWait: standard ? null : number(raw, 'prefetch_wait_seconds', 'io_wait_seconds'),
      compressionRatio: number(raw, 'compression_ratio') ?? (originalBytes != null && compressedBytes != null && compressedBytes > 0 ? originalBytes / compressedBytes : null),
      reconstructionError: number(raw, 'reconstruction_error', 'mean_absolute_error'),
      accuracy: number(raw, 'accuracy', 'accuracy_score'), perplexity: number(raw, 'perplexity'),
      kvHistory: kvPoints(first(raw, 'kv_history', 'kv_cache_history')),
    } satisfies AnalyticsRun
  }))
}

function parseCsv(text: string): BenchmarkRow[] {
  const lines: string[][] = []
  let fields: string[] = [], field = '', quoted = false
  for (let index = 0; index < text.length; index++) {
    const char = text[index]
    if (quoted) {
      if (char === '"' && text[index + 1] === '"') { field += '"'; index++ }
      else if (char === '"') quoted = false
      else field += char
    } else if (char === '"') quoted = true
    else if (char === ',') { fields.push(field); field = '' }
    else if (char === '\n') { fields.push(field.replace(/\r$/, '')); lines.push(fields); fields = []; field = '' }
    else field += char
  }
  if (quoted) throw new Error('CSV contains an unterminated quoted field.')
  if (field || fields.length) { fields.push(field.replace(/\r$/, '')); lines.push(fields) }
  const [headers, ...data] = lines
  if (!headers?.length || headers.some(header => !header) || new Set(headers).size !== headers.length) throw new Error('CSV header is invalid.')
  return data.filter(cells => cells.some(cell => cell !== '')).map(cells => {
    if (cells.length !== headers.length) throw new Error('CSV row does not match the header.')
    return Object.fromEntries(headers.map((header, index) => {
      const value = cells[index]
      if (value === '') return [header, null]
      try { return [header, JSON.parse(value)] } catch { return [header, value] }
    }))
  })
}

function validatedRows(value: unknown): BenchmarkRow[] {
  if (!Array.isArray(value) || !value.length || value.length > 5000 || !value.every(record)) throw new Error('Expected 1–5000 benchmark result rows.')
  if (!value.some(row => ['latency_seconds', 'peak_rss_bytes', 'throughput_per_second', 'tokens_per_second', 'time_to_first_token', 'time_to_first_token_seconds', 'compression_ratio', 'reconstruction_error', 'mean_absolute_error', 'accuracy', 'accuracy_score', 'perplexity', 'kv_history', 'kv_cache_history'].some(key => row[key] != null))) {
    throw new Error('No recognized measured benchmark fields were found.')
  }
  return value
}

export function importBenchmarkFile(text: string, file: File): BenchmarkDataset[] {
  if (file.size > 10 * 1024 * 1024) throw new Error('Benchmark files must be 10 MiB or smaller.')
  const fingerprint = `${file.name}:${file.size}:${file.lastModified}`
  if (file.name.toLowerCase().endsWith('.csv')) {
    const rows = validatedRows(parseCsv(text))
    const groups = new Map<string, BenchmarkRow[]>()
    for (const row of rows) {
      const group = label(row._dataset_id) || file.name
      if (!groups.has(group)) groups.set(group, [])
      groups.get(group)!.push(row)
    }
    return [...groups].map(([group, items], index) => {
      const sample = items[0]
      const environment = record(sample._environment_json) ? sample._environment_json : null
      const results = items.map(item => Object.fromEntries(Object.entries(item).filter(([key]) => !key.startsWith('_'))))
      return { id: `import:${fingerprint}:${index}`, source: label(sample._source) || group,
        format: 'csv', run_date: label(sample._run_date), artifact_modified_at: label(sample._artifact_modified_at),
        environment, metadata: { imported_from: file.name }, results }
    })
  }
  let parsed: unknown
  try { parsed = JSON.parse(text) } catch { throw new Error('Invalid JSON benchmark file.') }
  const inputs: BenchmarkRow[] = record(parsed) && Array.isArray(parsed.datasets)
    ? parsed.datasets.filter(record)
    : [Array.isArray(parsed) ? { results: parsed } : parsed].filter(record)
  if (!inputs.length) throw new Error('No benchmark datasets found.')
  return inputs.map((input, index) => ({
    id: `import:${fingerprint}:${index}`, source: label(input.source) || file.name, format: 'json',
    run_date: label(input.run_date), artifact_modified_at: label(input.artifact_modified_at),
    environment: record(input.environment) ? input.environment : null,
    metadata: record(input.metadata) ? input.metadata : { imported_from: file.name },
    results: validatedRows(input.results),
  }))
}

const csvCell = (value: unknown) => {
  const text = value == null ? '' : typeof value === 'object' ? JSON.stringify(value) : String(value)
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

export function exportSelectedJson(runs: AnalyticsRun[]) {
  const groups = new Map<string, BenchmarkDataset>()
  for (const run of runs) {
    const group = groups.get(run.dataset.id) || { ...run.dataset, results: [] }
    group.results.push(run.raw)
    groups.set(run.dataset.id, group)
  }
  return JSON.stringify({ datasets: [...groups.values()] }, null, 2) + '\n'
}

export function exportSelectedCsv(runs: AnalyticsRun[]) {
  const metadata = ['_dataset_id', '_source', '_run_date', '_artifact_modified_at', '_environment_json']
  const columns = [...metadata, ...new Set(runs.flatMap(run => Object.keys(run.raw)))]
  const lines = runs.map(run => {
    const prefix: BenchmarkRow = { _dataset_id: run.dataset.id, _source: run.dataset.source,
      _run_date: run.dataset.run_date, _artifact_modified_at: run.dataset.artifact_modified_at,
      _environment_json: run.dataset.environment }
    return columns.map(column => csvCell(column in prefix ? prefix[column] : run.raw[column])).join(',')
  })
  return [columns.map(csvCell).join(','), ...lines].join('\n') + '\n'
}

export function comparisonWarnings(runs: AnalyticsRun[]): string[] {
  if (runs.length < 2) return []
  const warnings: string[] = []
  const differences: Array<[string, (run: AnalyticsRun) => unknown]> = [
    ['model', run => run.model], ['device', run => run.device], ['workload', run => run.workload],
    ['batch size', run => run.batch], ['sequence length', run => run.sequenceLength],
    ['seed', run => run.seed], ['warm-ups', run => run.warmups], ['repeat count', run => run.repeats],
    ['hardware/software environment', run => run.dataset.environment ? JSON.stringify(run.dataset.environment) : null],
  ]
  for (const [name, read] of differences) {
    const values = runs.map(read)
    if (new Set(values.map(value => String(value))).size > 1) warnings.push(`Selected runs differ in ${name}.`)
    else if (values.every(value => value == null)) warnings.push(`${name} was not recorded; comparability cannot be verified.`)
  }
  if (new Set(runs.map(run => run.budget)).size > 1) warnings.push('Budgets differ; use this as a memory trade-off comparison, not an isolated policy comparison.')
  if (new Set(runs.map(run => run.precision)).size > 1) warnings.push('Precision differs and may change both accuracy and performance.')
  if (new Set(runs.map(run => run.budgetMode)).size > 1) warnings.push('Fixed and dynamic budget modes differ.')
  if (runs.some(run => run.deviceInferred || run.precisionInferred || run.budgetModeInferred)) warnings.push('CPU, FP32, and fixed mode labels for bundled suite runs are inferred from the current runner code; the artifacts do not record these fields.')
  if (runs.some(run => !run.dataset.run_date)) warnings.push('At least one run date was not recorded. Artifact modification time is shown separately.')
  return warnings
}
