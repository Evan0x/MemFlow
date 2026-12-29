"""Process memory reporting."""

from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class ProcessMemory:
    """Resident and virtual memory usage for a process, in bytes."""

    rss_bytes: int
    vms_bytes: int


def process_memory() -> ProcessMemory:
    """Return memory usage for the current Python process."""

    info = psutil.Process().memory_info()
    return ProcessMemory(rss_bytes=info.rss, vms_bytes=info.vms)
