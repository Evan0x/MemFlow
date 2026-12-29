"""Disk-backed tensor storage using safetensors."""

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from safetensors.torch import load_file, save_file

from .metadata import TensorMetadata
from .tensor_inspection import inspect_tensor


INDEX_NAME = "index.json"


@dataclass(frozen=True)
class IOStats:
    """Cumulative storage I/O counters."""

    bytes_read: int = 0
    bytes_written: int = 0
    io_duration_seconds: float = 0.0


class LazyTensor:
    """A tensor reference that is materialized only when requested."""

    def __init__(self, storage: "TensorStorage", tensor_id: str, metadata: TensorMetadata):
        self._storage = storage
        self.tensor_id = tensor_id
        self.metadata = metadata
        self._tensor: Optional[torch.Tensor] = None

    @property
    def is_materialized(self) -> bool:
        return self._tensor is not None

    def materialize(self) -> torch.Tensor:
        """Load and return the tensor, caching it on this handle."""
        if self._tensor is None:
            self._tensor = self._storage._read(self.tensor_id)
        return self._tensor


class TensorStorage:
    """Persistent local storage for tensors and their metadata."""

    def __init__(self, directory: Union[os.PathLike, str] = "~/.memflow/tensors"):
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._index_path = self.directory / INDEX_NAME
        self._index: Dict[str, Dict[str, Any]] = self._read_index()
        self._stats = IOStats()

    @property
    def stats(self) -> IOStats:
        return self._stats

    def save(self, tensor: torch.Tensor, tensor_id: Optional[str] = None) -> str:
        """Save a tensor and return its unique ID."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("tensor must be a torch.Tensor")
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        tensor_id = tensor_id or uuid.uuid4().hex
        if tensor_id in self._index:
            raise ValueError(f"tensor ID already exists: {tensor_id}")
        metadata = inspect_tensor(tensor)
        filename = f"{tensor_id}.safetensors"
        path = self.directory / filename
        started = time.perf_counter()
        save_file({"tensor": tensor.contiguous()}, str(path))
        self._stats = IOStats(self._stats.bytes_read, self._stats.bytes_written + path.stat().st_size,
                              self._stats.io_duration_seconds + time.perf_counter() - started)
        self._index[tensor_id] = {"file": filename, "metadata": _metadata_to_dict(metadata)}
        self._write_index()
        return tensor_id

    def load(self, tensor_id: str) -> LazyTensor:
        """Return a lazy tensor handle; call ``materialize()`` to read it."""
        record = self._record(tensor_id)
        return LazyTensor(self, tensor_id, _metadata_from_dict(record["metadata"]))

    def delete(self, tensor_id: str) -> None:
        record = self._record(tensor_id)
        path = self.directory / record["file"]
        try:
            path.unlink()
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"tensor file is missing: {path}") from exc
        del self._index[tensor_id]
        self._write_index()

    def list(self) -> List[str]:
        """List stored tensor IDs in stable order."""
        return sorted(self._index)

    def _read(self, tensor_id: str) -> torch.Tensor:
        record = self._record(tensor_id)
        path = self.directory / record["file"]
        if not path.is_file():
            raise FileNotFoundError(f"tensor file is missing: {path}")
        started = time.perf_counter()
        try:
            tensor = load_file(str(path), device="cpu")["tensor"]
        except (OSError, KeyError, ValueError) as exc:
            raise ValueError(f"invalid tensor file for ID {tensor_id}") from exc
        elapsed = time.perf_counter() - started
        self._stats = IOStats(self._stats.bytes_read + path.stat().st_size, self._stats.bytes_written,
                              self._stats.io_duration_seconds + elapsed)
        return tensor

    def _record(self, tensor_id: str) -> Dict[str, Any]:
        try:
            record = self._index[tensor_id]
            _metadata_from_dict(record["metadata"])
            return record
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid or missing metadata for tensor ID: {tensor_id}") from exc

    def _read_index(self) -> Dict[str, Dict[str, Any]]:
        if not self._index_path.exists():
            return {}
        try:
            data = json.loads(self._index_path.read_text())
            if not isinstance(data, dict):
                raise ValueError("index must be an object")
            return data
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid metadata index: {self._index_path}") from exc

    def _write_index(self) -> None:
        temporary = self._index_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._index, indent=2, sort_keys=True) + "\n")
        temporary.replace(self._index_path)


def _metadata_to_dict(metadata: TensorMetadata) -> Dict[str, Any]:
    return {"tensor_id": metadata.tensor_id, "shape": list(metadata.shape), "dtype": str(metadata.dtype),
            "logical_size_bytes": metadata.logical_size_bytes, "storage_size_bytes": metadata.storage_size_bytes,
            "device": metadata.device, "creation_time": metadata.creation_time.isoformat()}


def _metadata_from_dict(data: Dict[str, Any]) -> TensorMetadata:
    from datetime import datetime

    if not isinstance(data, dict) or not isinstance(data["shape"], list):
        raise ValueError("invalid tensor metadata")
    dtype = getattr(torch, str(data["dtype"]).replace("torch.", ""), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError("invalid tensor dtype")
    return TensorMetadata(int(data["tensor_id"]), tuple(int(x) for x in data["shape"]), dtype,
                          int(data["logical_size_bytes"]), int(data["storage_size_bytes"]),
                          str(data["device"]), datetime.fromisoformat(data["creation_time"]))
