export interface Metric { value: number | null; unit: string; available: boolean; reason?: string | null }
export interface RegistryEntry { tensor_name: string; size_bytes: number; dtype: string; resident: boolean; device?: string | null; access_count: number; pinned: boolean }
export interface TelemetryResponse { timestamp: number; session_id: string | null; metrics: Record<string, Metric>; registry?: RegistryEntry[]; events?: Array<Record<string, unknown>> }
export interface StatusResponse { timestamp: number; session_id: string | null; status: string; message?: string | null }
export interface ConfigResponse { timestamp: number; config: Record<string, unknown> }
export interface ConfigFieldCapability { editable: boolean; description: string; requires_restart: boolean; choices?: Array<string | number>; minimum?: number | null; maximum?: number | null; nullable: boolean; reason?: string | null }
export interface ConfigCapabilitiesResponse { timestamp: number; fields: Record<string, ConfigFieldCapability> }
export interface BenchmarkResult { policy: string; model_size: string; budget_bytes: number; batch_size: number; workload: string; prefetch: boolean; prefetch_depth: number; seed: number; warmups: number; repeats: number; latency_seconds?: number; throughput_per_second?: number; managed_peak_bytes?: number; peak_rss_bytes?: number; cache_hit_rate?: number | null; eviction_count?: number; prefetch_wait_seconds?: number; error?: string }
export interface BenchmarkDataset { id: string; source: string; format: string; run_date?: string | null; artifact_modified_at?: string | null; environment?: Record<string, unknown> | null; metadata?: Record<string, unknown>; results: Array<Record<string, unknown>> }
export interface BenchmarksResponse { timestamp: number; available: boolean; reason?: string | null; source?: string; environment?: Record<string, unknown> | null; results: BenchmarkResult[]; datasets?: BenchmarkDataset[] }
export interface SystemResponse { timestamp: number; system: Record<string, unknown> }
export interface ModelDescriptor { id: string; label: string; supported: boolean; available: boolean; source: string; device: string; context_length?: number; reason?: string }
export interface ModelsResponse { timestamp: number; models: ModelDescriptor[] }
export interface InferenceRuntime { profile?: string; budget_bytes: number; policy: string; prefetch_depth: number; scheduling_lookahead?: number; prefetch_enabled?: boolean; predictive_scheduling?: boolean; dynamic_budget?: boolean; min_budget_bytes?: number | null; max_budget_bytes?: number | null; kv_cache: boolean; kv_block_size: number; kv_budget_bytes: number | null; quantization: string; quantization_enabled?: boolean; device?: string; resolved_device?: string }
export interface InferenceStart { model_id: string; prompt: string; max_new_tokens: number; temperature: number; top_k: number; top_p: number; seed: number | null; runtime: InferenceRuntime }
export interface KVSample { timestamp: number; token: number; logical_bytes: number; resident_bytes: number; offloaded_bytes: number }
export interface InferenceSession { session_id: string; status: string; model_id: string; prompt: string; generated_text: string; generated_tokens: number; started_at: number; updated_at: number; elapsed_seconds: number; load_seconds?: number; time_to_first_token: number | null; tokens_per_second: number | null; peak_rss_bytes: number | null; kv_history: KVSample[]; summary: Record<string, number | null>; parameters: Record<string, unknown>; runtime: InferenceRuntime; error?: string; events: Array<Record<string, unknown>> }
export interface SessionResponse { timestamp: number; session: InferenceSession | null }
export interface ConfigUpdate { [key: string]: unknown }
export interface ExecutionOperation { operation_id: string; kind: string; inputs: string[]; outputs: string[]; position: number }
export interface ExecutionTensor { tensor_id: string; first_use: number; last_use: number; reusable_weight: boolean; temporary_activation: boolean; use_count: number }
export interface ExecutionPlan { operations: ExecutionOperation[]; tensors: ExecutionTensor[] }
export interface ExecutionResponse { timestamp: number; session_id: string | null; status: string; timeline: Array<Record<string, unknown>>; events: Array<Record<string, unknown>>; plan?: ExecutionPlan | null; schedule?: { decisions: Array<Record<string, unknown>>; metrics: Record<string, unknown> } }
export interface EngineResponse { timestamp: number; session_id: string | null; configuration: Record<string, unknown>; execution: Record<string, unknown> | null; memory: Record<string, number> | null; metrics: Record<string, unknown> | null }
