export interface Metric { value: number | null; unit: string; available: boolean; reason?: string | null }
export interface RegistryEntry { tensor_name: string; size_bytes: number; dtype: string; resident: boolean; access_count: number; pinned: boolean }
export interface TelemetryResponse { timestamp: number; session_id: string | null; metrics: Record<string, Metric>; registry?: RegistryEntry[]; events?: Array<Record<string, unknown>> }
export interface StatusResponse { timestamp: number; session_id: string | null; status: string; message?: string | null }
export interface ConfigResponse { timestamp: number; config: Record<string, unknown> }
export interface ConfigFieldCapability { editable: boolean; description: string; requires_restart: boolean; choices?: Array<string | number>; minimum?: number | null; maximum?: number | null; nullable: boolean; reason?: string | null }
export interface ConfigCapabilitiesResponse { timestamp: number; fields: Record<string, ConfigFieldCapability> }
export interface BenchmarkResult { policy: string; model_size: string; budget_bytes: number; batch_size: number; workload: string; prefetch: boolean; prefetch_depth: number; seed: number; warmups: number; repeats: number; latency_seconds?: number; throughput_per_second?: number; managed_peak_bytes?: number; peak_rss_bytes?: number; cache_hit_rate?: number | null; eviction_count?: number; prefetch_wait_seconds?: number; error?: string }
export interface BenchmarksResponse { timestamp: number; available: boolean; reason?: string | null; source?: string; environment?: Record<string, unknown> | null; results: BenchmarkResult[] }
export interface SystemResponse { timestamp: number; system: Record<string, unknown> }
export interface ModelsResponse { timestamp: number; models: Array<Record<string, unknown>> }
export interface InferenceStart { prompt: string; max_new_tokens: number }
export interface ConfigUpdate { [key: string]: unknown }
export interface ExecutionOperation { operation_id: string; kind: string; inputs: string[]; outputs: string[]; position: number }
export interface ExecutionTensor { tensor_id: string; first_use: number; last_use: number; reusable_weight: boolean; temporary_activation: boolean; use_count: number }
export interface ExecutionPlan { operations: ExecutionOperation[]; tensors: ExecutionTensor[] }
export interface ExecutionResponse { timestamp: number; session_id: string | null; status: string; timeline: Array<Record<string, unknown>>; events: Array<Record<string, unknown>>; plan?: ExecutionPlan | null; schedule?: { decisions: Array<Record<string, unknown>>; metrics: Record<string, unknown> } }
