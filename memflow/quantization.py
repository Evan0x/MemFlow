"""CPU-compatible tensor storage quantization."""

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import torch

from .storage import TensorStorage


@dataclass(frozen=True)
class QuantizedTensor:
    tensor_id: str
    shape: tuple
    original_dtype: str
    storage_dtype: str
    representation: str
    scale: Optional[float]
    original_bytes: int
    compressed_bytes: int
    metadata_bytes: int
    reconstruction_error: float = 0.0


class QuantizationManager:
    """Persist FP32/FP16/INT8 representations and restore computation tensors."""

    def __init__(self, storage: TensorStorage, manager=None):
        self.storage = storage
        self.manager = manager
        self._path = storage.directory / "quantization.json"
        self._metadata: Dict[str, Dict] = self._read_metadata()
        self.dequantization_seconds = 0.0
        self.temporary_dequantization_bytes = 0
        self.peak_temporary_dequantization_bytes = 0

    def save(self, tensor: torch.Tensor, representation: str = "fp32",
             tensor_id: Optional[str] = None) -> QuantizedTensor:
        representation = representation.lower()
        if representation not in {"fp32", "fp16", "int8"}:
            raise ValueError("representation must be fp32, fp16, or int8")
        original = tensor.detach().cpu()
        if representation == "int8":
            maximum = float(original.abs().max()) if original.numel() else 0.0
            scale = maximum / 127.0 if maximum else 1.0
            stored = torch.clamp(torch.round(original / scale), -127, 127).to(torch.int8)
            reconstruction_error = float((original - stored.to(original.dtype) * scale).abs().mean()) if original.numel() else 0.0
        else:
            scale = None
            stored = original.to(torch.float16 if representation == "fp16" else torch.float32)
            reconstruction_error = float((original - stored.to(original.dtype)).abs().mean()) if original.numel() else 0.0
        item = self.storage.save(stored, tensor_id or f"quant-{uuid.uuid4().hex}")
        compressed = (self.storage.directory / self.storage._index[item]["file"]).stat().st_size
        record = {"tensor_id": item, "shape": list(original.shape), "original_dtype": str(original.dtype),
                  "storage_dtype": str(stored.dtype), "representation": representation, "scale": scale,
                  "original_bytes": original.numel() * original.element_size(),
                  "compressed_bytes": compressed, "reconstruction_error": reconstruction_error}
        self._metadata[item] = record
        self._write_metadata()
        record["metadata_bytes"] = len(json.dumps(record).encode())
        return QuantizedTensor(item, tuple(original.shape), record["original_dtype"], record["storage_dtype"],
                               representation, scale, record["original_bytes"], compressed, record["metadata_bytes"],
                               reconstruction_error)

    def metadata(self, tensor_id: str) -> QuantizedTensor:
        record = self._metadata[tensor_id]
        return QuantizedTensor(tensor_id, tuple(record["shape"]), record["original_dtype"], record["storage_dtype"],
                               record["representation"], record["scale"], record["original_bytes"],
                               record["compressed_bytes"], len(json.dumps(record).encode()), record.get("reconstruction_error", 0.0))

    def materialize(self, tensor_id: str, computation_dtype: torch.dtype = torch.float32,
                    stored_tensor: Optional[torch.Tensor] = None) -> torch.Tensor:
        record = self._metadata[tensor_id]
        stored = (stored_tensor if stored_tensor is not None else
                  self.manager.retrieve(tensor_id) if self.manager is not None else
                  self.storage.load(tensor_id).materialize())
        started = time.perf_counter()
        if record["representation"] == "int8":
            tensor = stored.to(computation_dtype) * float(record["scale"])
        else:
            tensor = stored.to(computation_dtype)
        if self.manager is not None:
            self.manager.backend.synchronize()
        elapsed = time.perf_counter() - started
        self.dequantization_seconds += elapsed
        self.temporary_dequantization_bytes += tensor.numel() * tensor.element_size()
        self.peak_temporary_dequantization_bytes = max(self.peak_temporary_dequantization_bytes,
                                                       self.temporary_dequantization_bytes)
        if self.manager is not None:
            record_obj = self.manager.records.get(tensor_id)
            if record_obj is not None:
                record_obj.storage_dtype = record["storage_dtype"]
                record_obj.computation_dtype = str(computation_dtype)
                record_obj.dequantization_seconds += elapsed
            if hasattr(self.manager.policy, "observe_dequantization"):
                self.manager.policy.observe_dequantization(tensor_id, elapsed)
        self.temporary_dequantization_bytes -= tensor.numel() * tensor.element_size()
        return tensor

    def _read_metadata(self) -> Dict[str, Dict]:
        if not self._path.exists():
            return {}
        return json.loads(self._path.read_text())

    def _write_metadata(self) -> None:
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._metadata, indent=2, sort_keys=True) + "\n")
        temporary.replace(self._path)
