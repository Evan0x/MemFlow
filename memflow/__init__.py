"""Public API for MemFlow tensor storage and memory-constrained inference."""

__version__ = "0.3.0"

from .device import DeviceBackend, DeviceMemory, mps_available
from .metadata import TensorMetadata
from .profiler import ProcessMemory, process_memory
from .tensor_inspection import inspect_tensor
from .storage import IOStats, LazyTensor, TensorStorage
from .memory_manager import MemoryManager, TensorRecord
from .eviction import AdaptivePolicy, EvictionPolicy, FIFOPolicy, LRUPolicy, LFUPolicy
from .layer_executor import LayerExecutionStats, LayerExecutor
from .prefetch import PrefetchStats, Prefetcher
from .gpt2 import GPT2Adapter, GenerationMetrics
from .execution_graph import ExecutionGraph, OperationNode, TensorLifetime
from .predictive_scheduler import PredictiveScheduler, SchedulingDecision
from .memory_budget import DynamicBudgetController, MemoryPressure, MemoryPressureMonitor
from .kv_cache import KVBlock, KVCacheManager
from .kv_pool import KVCacheBlock, KVBlockPool
from .prefix_cache import PrefixCacheManager
from .quantization import QuantizationManager, QuantizedTensor
from .config import EngineConfig, PROFILES
from .engine import MemFlowEngine, EngineEvent
from .session import InferenceSession
from .batching import ContinuousBatchingEngine
from .accounting import SharedMemoryAccounting, ManagedMemorySnapshot
from .request_manager import InferenceRequest, RequestManager, RequestQueue, RequestState
from .request_scheduling import (RequestSchedulingPolicy, RequestSchedulingContext,
                                 FIFORequestPolicy, ShortestEstimatedJobFirstPolicy,
                                 PriorityPolicy, FairAgingPolicy, AdaptiveRequestPolicy,
                                 make_request_policy)
from .model_manager import ModelConfiguration, ModelRegistry, ModelManager, GlobalMemoryCoordinator

__all__ = [
    "DeviceBackend",
    "DeviceMemory",
    "mps_available",
    "ProcessMemory",
    "TensorMetadata",
    "inspect_tensor",
    "process_memory",
    "IOStats",
    "LazyTensor",
    "TensorStorage",
    "MemoryManager",
    "TensorRecord",
    "EvictionPolicy",
    "FIFOPolicy",
    "LRUPolicy",
    "LFUPolicy",
    "AdaptivePolicy",
    "LayerExecutionStats",
    "LayerExecutor",
    "PrefetchStats",
    "Prefetcher",
    "GPT2Adapter",
    "GenerationMetrics",
    "ExecutionGraph",
    "OperationNode",
    "TensorLifetime",
    "PredictiveScheduler",
    "SchedulingDecision",
    "DynamicBudgetController",
    "MemoryPressure",
    "MemoryPressureMonitor",
    "KVBlock",
    "KVCacheBlock",
    "KVBlockPool",
    "PrefixCacheManager",
    "KVCacheManager",
    "QuantizationManager",
    "QuantizedTensor",
    "EngineConfig", "PROFILES", "MemFlowEngine", "EngineEvent",
    "SharedMemoryAccounting", "ManagedMemorySnapshot",
    "InferenceRequest", "RequestManager", "RequestQueue", "RequestState", "InferenceSession",
    "ContinuousBatchingEngine",
    "RequestSchedulingPolicy", "RequestSchedulingContext", "FIFORequestPolicy",
    "ShortestEstimatedJobFirstPolicy", "PriorityPolicy", "FairAgingPolicy",
    "AdaptiveRequestPolicy", "make_request_policy",
    "ModelConfiguration", "ModelRegistry", "ModelManager", "GlobalMemoryCoordinator",
]
