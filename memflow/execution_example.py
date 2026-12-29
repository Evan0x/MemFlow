"""Compare LayerExecutor with ordinary PyTorch execution."""

import tempfile

import torch
from torch import nn

from .layer_executor import LayerExecutor
from .storage import TensorStorage


def main() -> None:
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    inputs = torch.randn(3, 4)
    with tempfile.TemporaryDirectory() as directory:
        executor = LayerExecutor(model, TensorStorage(directory), budget_bytes=256, policy="adaptive")
        executor.configure_prefetch(depth=2, enabled=True)
        with torch.inference_mode():
            normal = model(inputs)
        managed = executor(inputs)
        print(f"Outputs match: {torch.allclose(normal, managed)}")
        print(f"Managed peak bytes: {executor.memory_manager.peak_managed_bytes}")
        for stats in executor.last_stats:
            print(stats)
        print(f"Prefetch stats: {executor.prefetcher.stats}")
        executor.close()


if __name__ == "__main__":
    main()
