"""Execution DAG and tensor lifetime analysis."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class OperationNode:
    operation_id: str
    kind: str
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    position: int


@dataclass(frozen=True)
class TensorLifetime:
    tensor_id: str
    first_use: int
    last_use: int
    reusable_weight: bool
    temporary_activation: bool
    use_count: int


class ExecutionGraph:
    """A small DAG representation for a known execution order."""

    def __init__(self):
        self.operations: List[OperationNode] = []
        self.lifetimes: Dict[str, TensorLifetime] = {}
        self._uses: Dict[str, List[int]] = {}
        self._weights = set()
        self._activations = set()

    def add_operation(self, operation_id: str, kind: str, inputs: Iterable[str],
                      outputs: Iterable[str]) -> OperationNode:
        node = OperationNode(operation_id, kind, tuple(inputs), tuple(outputs), len(self.operations))
        self.operations.append(node)
        for tensor_id in node.inputs + node.outputs:
            self._uses.setdefault(tensor_id, []).append(node.position)
        return node

    def mark_weight(self, tensor_id: str) -> None:
        self._weights.add(tensor_id)

    def mark_activation(self, tensor_id: str) -> None:
        self._activations.add(tensor_id)

    def finalize(self) -> "ExecutionGraph":
        self.lifetimes = {
            tensor_id: TensorLifetime(
                tensor_id, min(uses), max(uses), tensor_id in self._weights,
                tensor_id in self._activations, len(uses)
            ) for tensor_id, uses in self._uses.items()
        }
        return self

    def upcoming_requirements(self, position: int, depth: int) -> List[str]:
        """Return unique model tensors needed by the next ``depth`` operations."""
        result = []
        seen = set()
        for node in self.operations[position + 1:position + 1 + depth]:
            for tensor_id in node.inputs:
                lifetime = self.lifetimes.get(tensor_id)
                if lifetime and lifetime.reusable_weight and tensor_id not in seen:
                    result.append(tensor_id); seen.add(tensor_id)
        return result

    def safe_to_release(self, tensor_id: str, position: int) -> bool:
        lifetime = self.lifetimes.get(tensor_id)
        return bool(lifetime and lifetime.last_use <= position and not lifetime.reusable_weight)

    def to_dict(self) -> Dict:
        return {"operations": [node.__dict__ for node in self.operations],
                "tensors": [lifetime.__dict__ for lifetime in self.lifetimes.values()]}

    def export_json(self, path: str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

