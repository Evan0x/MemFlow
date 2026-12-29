"""Minimal FIFO eviction example."""

import tempfile

import torch

from .memory_manager import MemoryManager
from .storage import TensorStorage


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        storage = TensorStorage(directory)
        manager = MemoryManager(budget_bytes=4 * 4, storage=storage, policy="fifo")
        first = manager.register(torch.ones(4, dtype=torch.float32))
        second = manager.register(torch.zeros(4, dtype=torch.float32))
        print(f"Managed bytes: {manager.managed_bytes}/{manager.budget_bytes}")
        print(f"First resident after FIFO eviction: {manager.records[first].resident}")
        print(f"Second value: {manager.retrieve(second)}")
        print(f"First loaded from disk: {manager.retrieve(first)}")
        print(f"Peak managed bytes: {manager.peak_managed_bytes}")
        print(f"Process RSS: {manager.process_memory().rss_bytes:,} bytes")


if __name__ == "__main__":
    main()
