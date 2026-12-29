"""Memory-constrained sequential model execution."""

import time
from dataclasses import dataclass
from typing import Dict, List

import torch
from torch import nn
from torch.nn import functional as F

from .memory_manager import MemoryManager
from .storage import TensorStorage
from .prefetch import Prefetcher


@dataclass(frozen=True)
class LayerExecutionStats:
    layer_index: int
    layer_type: str
    loading_seconds: float
    computation_seconds: float
    managed_bytes: int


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
                 policy="fifo"):
        self.storage = storage
        self.memory_manager = MemoryManager(budget_bytes, storage=storage, policy=policy)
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
        self.prefetcher = Prefetcher(self.memory_manager, depth=0, enabled=False)
        if hasattr(self.memory_manager.policy, "set_execution_order"):
            order = [item for layer in self._layers if layer.kind == "linear"
                     for item in ([layer.weight_id, layer.bias_id] if layer.bias_id else [layer.weight_id])]
            self.memory_manager.policy.set_execution_order(order)

    def configure_prefetch(self, depth: int = 1, enabled: bool = True) -> None:
        self.prefetcher.close()
        self.prefetcher = Prefetcher(self.memory_manager, depth=depth, enabled=enabled)

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.execute(inputs)

    def execute(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run all layers in their original order and return the output."""
        output = inputs
        self.last_stats: List[LayerExecutionStats] = []
        for index, layer in enumerate(self._layers):
            if layer.kind == "linear":
                self.prefetcher.wait(layer.weight_id)
                if layer.bias_id:
                    self.prefetcher.wait(layer.bias_id)
            loading_started = time.perf_counter()
            if layer.kind == "linear":
                weight = self.memory_manager.retrieve(layer.weight_id)
                bias = self.memory_manager.retrieve(layer.bias_id) if layer.bias_id else None
                loading_seconds = time.perf_counter() - loading_started
                self._schedule_upcoming(index)
                compute_started = time.perf_counter()
                try:
                    with torch.inference_mode():
                        output = F.linear(output, weight, bias)
                finally:
                    if bias is not None:
                        self.memory_manager.release(layer.bias_id)
                    self.memory_manager.release(layer.weight_id)
            else:
                loading_seconds = time.perf_counter() - loading_started
                compute_started = time.perf_counter()
                with torch.inference_mode():
                    output = getattr(F, layer.kind)(output)
            self.last_stats.append(LayerExecutionStats(
                index, layer.kind, loading_seconds, time.perf_counter() - compute_started,
                self.memory_manager.managed_bytes))
            self.prefetcher.adapt(self.memory_manager.budget_bytes - self.memory_manager.managed_bytes,
                                  loading_seconds, time.perf_counter() - compute_started)
        return output

    def _schedule_upcoming(self, index: int) -> None:
        upcoming = []
        for next_layer in self._layers[index + 1:index + 1 + self.prefetcher.depth]:
            if next_layer.kind == "linear":
                upcoming.extend([next_layer.weight_id, next_layer.bias_id] if next_layer.bias_id else [next_layer.weight_id])
        self.prefetcher.schedule(upcoming)

    def close(self) -> None:
        self.prefetcher.close()
