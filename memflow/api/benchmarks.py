"""Read-only benchmark artifact discovery for the local dashboard."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def _csv_value(value):
    if value is None or value == "":
        return None
    try:
        return json.loads(value)
    except ValueError:
        return value


def _read_dataset(directory, source):
    json_path = directory / "results.json"
    csv_path = directory / "results.csv"
    if json_path.is_file():
        try:
            payload = json.loads(json_path.read_text())
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise ValueError("invalid benchmark JSON")
            rows = payload["results"]
            environment = payload.get("environment")
            metadata = {key: value for key, value in payload.items()
                        if key not in {"environment", "results"}}
            path, fmt = json_path, "json"
        except (OSError, ValueError, TypeError):
            rows = None
    else:
        rows = None
    if rows is None and csv_path.is_file():
        try:
            with csv_path.open(newline="") as handle:
                rows = [{key: _csv_value(value) for key, value in row.items()}
                        for row in csv.DictReader(handle)]
            environment, metadata, path, fmt = None, {}, csv_path, "csv"
        except (OSError, csv.Error, ValueError):
            rows = None
    if rows is None:
        return None
    rows = [row for row in rows if isinstance(row, dict)]
    if not rows:
        return None
    return {
        "id": f"{source}/{directory.name}", "source": source, "format": fmt,
        "artifact_modified_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "run_date": metadata.get("run_date") or metadata.get("generated_at"),
        "environment": environment if isinstance(environment, dict) else None,
        "metadata": metadata, "results": rows,
    }


def benchmark_payload(root: Path, timestamp: float):
    """Prefer JSON over matching CSV; never execute a benchmark from this path."""
    datasets = []
    for source in ("benchmark-results-after", "benchmark-results", "benchmark-results-serving"):
        base = root / source
        if not base.is_dir():
            continue
        directories = sorted((item for item in base.glob("budget-*") if item.is_dir()),
                             key=lambda item: item.name)
        if (base / "results.json").is_file() or (base / "results.csv").is_file():
            directories.insert(0, base)
        for directory in directories:
            dataset = _read_dataset(directory, source)
            if dataset is not None:
                datasets.append(dataset)
    preferred = next((source for source in ("benchmark-results-after", "benchmark-results", "benchmark-results-serving")
                      if any(dataset["source"] == source for dataset in datasets)), None)
    environment = next((dataset["environment"] for dataset in datasets
                        if dataset["source"] == preferred and dataset["environment"]), None)
    legacy_rows = [row for dataset in datasets
                   if dataset["source"] == preferred and (environment is None or dataset["environment"] == environment)
                   for row in dataset["results"]]
    return {"timestamp": timestamp, "available": bool(datasets),
            "reason": None if datasets else "No readable local benchmark results found",
            "source": preferred, "environment": environment, "results": legacy_rows,
            "datasets": datasets}
