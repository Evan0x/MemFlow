"""Data structures describing tensors."""

from dataclasses import dataclass
from datetime import datetime
from typing import Tuple

import torch


@dataclass(frozen=True)
class TensorMetadata:
    """Metadata for one tensor, including logical rather than storage size."""

    tensor_id: int
    shape: Tuple[int, ...]
    dtype: torch.dtype
    logical_size_bytes: int
    storage_size_bytes: int
    device: str
    creation_time: datetime
