"""Memory-constrained sequential model execution."""

import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Dict, List

import torch
from torch import nn
from torch.nn import functional as F

from .memory_manager import MemoryManager
from .storage import TensorStorage
from .prefetch import Prefetcher
from .execution_graph import ExecutionGraph
from .predictive_scheduler import PredictiveScheduler
from .device import DeviceBackend


@dataclass(frozen=True)
class LayerExecutionStats:
    layer_index: int
    layer_type: str
    loading_seconds: float
    computation_seconds: float
    managed_bytes: int
    device: str = "cpu"


@dataclass(frozen=True)
class _Layer:
    kind: str
    weight_id: str = ""
    bias_id: str = ""


class LayerExecutor:
    """Execute supported sequential layers while loading weights on demand.

    The cache budget covers managed layer parameters only. It explicitly
    excludes activations, temporary tensors, and PyTorch/runtime overhead.
    """

    _ACTIVATIONS: Dict[type, str] = {
        nn.ReLU: "relu", nn.GELU: "gelu", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh"
    }

    def __init__(self, model: nn.Sequential, storage: TensorStorage, budget_bytes: int,
                 policy="fifo", device: str = "cpu"):
        self.storage = storage
        self.backend = DeviceBackend(device)
        self.memory_manager = MemoryManager(budget_bytes, storage=storage, policy=policy, device=self.backend)
        self._layers: List[_Layer] = []
        for layer in model:
            if isinstance(layer, nn.Linear):
                layer_bytes = layer.weight.numel() * layer.weight.element_size()
                if layer.bias is not None:
                    layer_bytes += layer.bias.numel() * layer.bias.element_size()
                if layer_bytes > budget_bytes:
                    raise MemoryError(
                        f"layer requires {layer_bytes} parameter bytes, larger than budget {budget_bytes}"
                    )
                weight_id = storage.save(layer.weight.detach().cpu())
                bias_id = storage.save(layer.bias.detach().cpu()) if layer.bias is not None else ""
                self.memory_manager.register_offloaded(weight_id)
                if bias_id:
                    self.memory_manager.register_offloaded(bias_id)
                self._layers.append(_Layer("linear", weight_id, bias_id))
            elif type(layer) in self._ACTIVATIONS:
                self._layers.append(_Layer(self._ACTIVATIONS[type(layer)]))
            else:
                raise TypeError(f"unsupported layer: {type(layer).__name__}")
        self.execution_graph = self._build_graph()
        self.prefetcher = Prefetcher(self.memory_manager, depth=0, enabled=False)
        self.scheduler = PredictiveScheduler(self.execution_graph, self.memory_manager, self.prefetcher,
                                             lookahead=0, enabled=False)
        if hasattr(self.memory_manager.policy, "set_execution_order"):
            order = [item for layer in self._layers if layer.kind == "linear"
                     for item in ([layer.weight_id, layer.bias_id] if layer.bias_id else [layer.weight_id])]
            self.memory_manager.policy.set_execution_order(order)
            if hasattr(self.memory_manager.policy, "set_lifetimes"):
                self.memory_manager.policy.set_lifetimes(self.execution_graph.lifetimes)

    def configure_prefetch(self, depth: int = 1, enabled: bool = True) -> None:
        self.prefetcher.close()
        self.prefetcher = Prefetcher(self.memory_manager, depth=depth, enabled=enabled)
        self.scheduler = PredictiveScheduler(self.execution_graph, self.memory_manager, self.prefetcher,
                                             lookahead=depth, enabled=enabled)

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.execute(inputs)

    def execute(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run all layers in their original order and return the output."""
        output = self.backend.materialize(inputs)
        self.last_stats: List[LayerExecutionStats] = []
        for index, layer in enumerate(self._layers):
            if hasattr(self.memory_manager.policy, "set_execution_position"):
                self.memory_manager.policy.set_execution_position(index)
            self.scheduler.prepare(index)
            if layer.kind == "linear":
                self.scheduler.wait(layer.weight_id)
                if layer.bias_id:
                    self.scheduler.wait(layer.bias_id)
            loading_started = time.perf_counter()
            if layer.kind == "linear":
                weight = bias = None
                try:
                    with ExitStack() as pinned:
                        weight = pinned.enter_context(self.memory_manager.pin(layer.weight_id))
                        bias = pinned.enter_context(self.memory_manager.pin(layer.bias_id)) if layer.bias_id else None
                        self.backend.synchronize()
                        loading_seconds = time.perf_counter() - loading_started
                        self.scheduler.prepare(index)
                        compute_started = time.perf_counter()
                        with torch.inference_mode():
                            output = self.backend.run("linear", F.linear, output, weight, bias)
                        self.backend.synchronize()
                        computation_seconds = time.perf_counter() - compute_started
                finally:
                    if bias is not None:
                        self.memory_manager.release(layer.bias_id)
                    self.memory_manager.release(layer.weight_id)
                    weight = bias = None
            else:
                loading_seconds = time.perf_counter() - loading_started
                compute_started = time.perf_counter()
                with torch.inference_mode():
                    output = self.backend.run(layer.kind, getattr(F, layer.kind), output)
                self.backend.synchronize()
                computation_seconds = time.perf_counter() - compute_started
            self.last_stats.append(LayerExecutionStats(
                index, layer.kind, loading_seconds, computation_seconds,
                self.memory_manager.managed_bytes, self.backend.name))
            self.prefetcher.adapt(self.memory_manager.budget_bytes - self.memory_manager.managed_bytes,
                                  loading_seconds, computation_seconds)
            self.scheduler.revise(index, computation_seconds, loading_seconds)
            self.scheduler.evict_expired(index)
        return output

    def _build_graph(self) -> ExecutionGraph:
        graph = ExecutionGraph()
        previous = "activation:0"
        graph.mark_activation(previous)
        for index, layer in enumerate(self._layers):
            output = f"activation:{index + 1}"
            inputs = [previous]
            if layer.kind == "linear":
                inputs.extend([layer.weight_id] + ([layer.bias_id] if layer.bias_id else []))
                for tensor_id in inputs[1:]: graph.mark_weight(tensor_id)
            graph.add_operation(f"layer:{index}", layer.kind, inputs, [output])
            graph.mark_activation(output)
            previous = output
        return graph.finalize()

    def export_execution_plan(self, path: str) -> None:
        self.execution_graph.export_json(path)

    def export_schedule(self, path: str) -> None:
        self.scheduler.export_json(path)

    def close(self) -> None:
        self.prefetcher.close()
