"""Discover approved local GPT-2 checkpoints for the localhost API."""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..device import mps_available


def _model_root() -> Path:
    project = Path(__file__).resolve().parents[2]
    return Path(os.environ.get("MEMFLOW_MODEL_DIR", str(project / "models"))).expanduser()


def _checkpoint_info(directory: Path) -> Optional[Dict]:
    if not (directory / "config.json").is_file() or not (directory / "model.safetensors").is_file():
        return None
    if not ((directory / "tokenizer.json").is_file() or
            ((directory / "vocab.json").is_file() and (directory / "merges.txt").is_file())):
        return None
    try:
        config = json.loads((directory / "config.json").read_text())
        if config.get("model_type") != "gpt2":
            return None
        context_length = int(config.get("n_positions", 1024))
        if context_length < 1:
            return None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return {"context_length": context_length}


def available_models() -> Tuple[List[Dict], Dict[str, Path]]:
    """Return descriptors and server-resolved paths; clients cannot supply paths."""
    models: List[Dict] = []
    paths: Dict[str, Path] = {}
    devices = "cpu,mps" if mps_available() else "cpu"
    root = _model_root()
    if root.is_dir():
        for directory in sorted(root.iterdir()):
            if (not directory.is_dir() or not re.fullmatch(r"[A-Za-z0-9._-]+", directory.name)
                    or not directory.resolve().is_relative_to(root.resolve())):
                continue
            info = _checkpoint_info(directory)
            if info is None:
                continue
            model_id = f"local:{directory.name}"
            models.append({"id": model_id, "label": directory.name, "supported": True,
                           "available": True, "source": "local models directory", "device": devices, **info})
            paths[model_id] = directory

    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        snapshots = Path(HF_HUB_CACHE) / "models--gpt2" / "snapshots"
        if snapshots.is_dir():
            for directory in sorted(snapshots.iterdir(), reverse=True):
                info = _checkpoint_info(directory) if directory.is_dir() else None
                if info is not None:
                    paths["gpt2"] = directory
                    models.insert(0, {"id": "gpt2", "label": "GPT-2 small", "supported": True,
                                      "available": True, "source": "local Hugging Face cache", "device": devices, **info})
                    break
    except ImportError:
        pass
    if "gpt2" not in paths:
        models.insert(0, {"id": "gpt2", "label": "GPT-2 small", "supported": True,
                          "available": False, "source": "local Hugging Face cache", "device": devices,
                          "reason": "Complete local checkpoint and tokenizer not found"})
    return models, paths
