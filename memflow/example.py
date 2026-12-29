"""Runnable Phase 1 example."""

import torch

from . import inspect_tensor, process_memory


def main() -> None:
    tensors = [torch.zeros(2, 3), torch.arange(12, dtype=torch.float64).reshape(3, 4)]
    for tensor in tensors:
        metadata = inspect_tensor(tensor)
        print(metadata)

    memory = process_memory()
    print(f"Process memory: RSS={memory.rss_bytes:,} bytes, VMS={memory.vms_bytes:,} bytes")


if __name__ == "__main__":
    main()
