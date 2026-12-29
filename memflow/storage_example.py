"""Minimal TensorStorage usage example."""

import tempfile

import torch

from .storage import TensorStorage


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        storage = TensorStorage(directory)
        tensor_id = storage.save(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        lazy = storage.load(tensor_id)
        print(f"IDs: {storage.list()}")
        print(f"Metadata: {lazy.metadata}")
        print(f"Materialized before request: {lazy.is_materialized}")
        print(f"Loaded tensor:\n{lazy.materialize()}")
        print(f"I/O stats: {storage.stats}")


if __name__ == "__main__":
    main()
