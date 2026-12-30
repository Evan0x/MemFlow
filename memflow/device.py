"""CPU and Apple MPS execution selection and observable device metrics."""

from dataclasses import dataclass
from typing import Optional

import torch


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_built() and backend.is_available())


@dataclass(frozen=True)
class DeviceMemory:
    allocated_bytes: Optional[int]
    driver_allocated_bytes: Optional[int]
    recommended_max_bytes: Optional[int]


class DeviceBackend:
    """Select an execution device; explicit MPS requests fail when unavailable."""

    def __init__(self, device: str = "cpu"):
        if device not in {"cpu", "mps", "auto"}:
            raise ValueError("device must be 'cpu', 'mps', or 'auto'")
        if device == "mps" and not mps_available():
            raise RuntimeError("MPS is unavailable on this PyTorch build or Mac; use device='cpu'")
        self.requested = device
        self.name = "mps" if device == "mps" or device == "auto" and mps_available() else "cpu"
        self.device = torch.device(self.name)

    def materialize(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.run("tensor transfer", tensor.to, self.device)

    def synchronize(self) -> None:
        if self.name == "mps":
            torch.mps.synchronize()

    def memory(self) -> DeviceMemory:
        if self.name != "mps":
            return DeviceMemory(None, None, None)
        def read(name):
            method = getattr(torch.mps, name, None)
            try:
                return int(method()) if method is not None else None
            except (RuntimeError, NotImplementedError):
                return None
        return DeviceMemory(read("current_allocated_memory"), read("driver_allocated_memory"),
                            read("recommended_max_memory"))

    def run(self, label: str, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except (RuntimeError, NotImplementedError) as exc:
            if self.name != "mps":
                raise
            raise RuntimeError(f"MPS {label} failed: {exc}. Restart this inference on CPU with device='cpu'; no implicit device fallback is performed.") from exc
