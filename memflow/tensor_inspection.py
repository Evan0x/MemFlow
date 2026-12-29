"""Utilities for inspecting PyTorch tensors."""

from datetime import datetime, timezone

import torch

from .metadata import TensorMetadata


def inspect_tensor(tensor: torch.Tensor) -> TensorMetadata:
    """Return metadata for ``tensor``.

    Logical size is ``numel * element_size`` and deliberately differs from
    ``tensor.untyped_storage().nbytes()`` for views or tensors with offsets.
    """

    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a torch.Tensor")

    return TensorMetadata(
        tensor_id=id(tensor),
        shape=tuple(tensor.shape),
        dtype=tensor.dtype,
        logical_size_bytes=tensor.numel() * tensor.element_size(),
        storage_size_bytes=tensor.untyped_storage().nbytes(),
        device=str(tensor.device),
        creation_time=datetime.now(timezone.utc),
    )
