"""Budgeted resident-tensor management over :mod:`memflow.storage`."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Deque, Dict, Iterator, Optional

import torch

from .metadata import TensorMetadata
from .profiler import ProcessMemory, process_memory
from .storage import TensorStorage


@dataclass
class TensorRecord:
    """Manager state for one registered tensor."""

    metadata: TensorMetadata
    tensor: Optional[torch.Tensor] = None
    access_count: int = 0
    last_access_time: Optional[datetime] = None
    pin_count: int = 0

    @property
    def resident(self) -> bool:
        return self.tensor is not None


class MemoryManager:
    """Keep registered tensors within a logical-byte resident memory budget."""

    def __init__(self, budget_bytes: int, storage: Optional[TensorStorage] = None):
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be greater than zero")
        self.budget_bytes = budget_bytes
        self.storage = storage or TensorStorage()
        self._records: Dict[str, TensorRecord] = {}
        self._fifo: Deque[str] = deque()
        self.current_managed_bytes = 0
        self.peak_managed_bytes = 0

    @property
    def managed_bytes(self) -> int:
        return self.current_managed_bytes

    @property
    def records(self) -> Dict[str, TensorRecord]:
        """Return the registry for inspection; tensor references are not copied."""
        return self._records

    def register(self, tensor: torch.Tensor, tensor_id: Optional[str] = None) -> str:
        """Persist and make a tensor resident, evicting unpinned tensors FIFO."""
        metadata_bytes = tensor.numel() * tensor.element_size()
        if metadata_bytes > self.budget_bytes:
            raise MemoryError(f"tensor requires {metadata_bytes} bytes, larger than budget {self.budget_bytes}")
        tensor_id = self.storage.save(tensor, tensor_id)
        record = TensorRecord(metadata=self.storage.load(tensor_id).metadata, tensor=tensor)
        self._records[tensor_id] = record
        self._fifo.append(tensor_id)
        self._make_room(metadata_bytes, exclude=tensor_id)
        self.current_managed_bytes += metadata_bytes
        self.peak_managed_bytes = max(self.peak_managed_bytes, self.current_managed_bytes)
        return tensor_id

    def retrieve(self, tensor_id: str) -> torch.Tensor:
        """Return a resident tensor, loading it from disk when offloaded."""
        record = self._record(tensor_id)
        if not record.resident:
            size = record.metadata.logical_size_bytes
            if size > self.budget_bytes:
                raise MemoryError(f"tensor requires {size} bytes, larger than budget {self.budget_bytes}")
            self._make_room(size)
            record.tensor = self.storage.load(tensor_id).materialize()
            self.current_managed_bytes += size
            self.peak_managed_bytes = max(self.peak_managed_bytes, self.current_managed_bytes)
            self._fifo.append(tensor_id)
        record.access_count += 1
        record.last_access_time = datetime.now(timezone.utc)
        return record.tensor  # type: ignore[return-value]

    def release(self, tensor_id: str) -> None:
        """Release a resident reference while retaining its disk-backed copy."""
        self.offload(tensor_id)

    def offload(self, tensor_id: str) -> None:
        record = self._record(tensor_id)
        if record.pin_count:
            raise RuntimeError(f"cannot offload pinned tensor: {tensor_id}")
        if record.tensor is not None:
            record.tensor = None
            self.current_managed_bytes -= record.metadata.logical_size_bytes

    @contextmanager
    def pin(self, tensor_id: str) -> Iterator[torch.Tensor]:
        """Pin a retrieved tensor for the duration of a context."""
        record = self._record(tensor_id)
        record.pin_count += 1
        try:
            yield self.retrieve(tensor_id)
        finally:
            record.pin_count -= 1

    def process_memory(self) -> ProcessMemory:
        """Report actual process memory separately from managed cache memory."""
        return process_memory()

    def _make_room(self, required: int, exclude: Optional[str] = None) -> None:
        while self.current_managed_bytes + required > self.budget_bytes:
            evicted = False
            for _ in range(len(self._fifo)):
                candidate = self._fifo.popleft()
                record = self._records.get(candidate)
                if candidate == exclude or record is None or not record.resident:
                    continue
                if record.pin_count:
                    self._fifo.append(candidate)
                    continue
                record.tensor = None
                self.current_managed_bytes -= record.metadata.logical_size_bytes
                evicted = True
                break
            if not evicted:
                raise MemoryError("cache budget cannot be satisfied: all resident tensors are pinned")

    def _record(self, tensor_id: str) -> TensorRecord:
        try:
            return self._records[tensor_id]
        except KeyError as exc:
            raise KeyError(f"unknown tensor ID: {tensor_id}") from exc
