"""Explicit startup-only downloader for approved local GPT-2 checkpoints.

Public HTTP endpoints never call this module. Set MEMFLOW_DOWNLOAD_MODEL_IDS
before process startup to download one of the exact IDs in APPROVED_MODELS.
"""

import os

from .models import _checkpoint_info, _model_root

APPROVED_MODELS = {"gpt2": "openai-community/gpt2"}
ALLOWED_FILES = [
    "config.json", "model.safetensors", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "generation_config.json",
]


def main():
    requested = [item.strip() for item in os.environ.get("MEMFLOW_DOWNLOAD_MODEL_IDS", "").split(",") if item.strip()]
    if not requested:
        return
    unknown = sorted(set(requested) - set(APPROVED_MODELS))
    if unknown:
        raise SystemExit("unsupported startup download ID(s): " + ", ".join(unknown))

    from huggingface_hub import snapshot_download

    root = _model_root()
    root.mkdir(parents=True, exist_ok=True)
    revision = os.environ.get("MEMFLOW_GPT2_REVISION", "main")
    for model_id in dict.fromkeys(requested):
        target = root / model_id
        if _checkpoint_info(target) is not None:
            continue
        print(f"Downloading approved checkpoint {model_id} ({APPROVED_MODELS[model_id]}) at revision {revision}", flush=True)
        snapshot_download(repo_id=APPROVED_MODELS[model_id], revision=revision,
                          local_dir=str(target), allow_patterns=ALLOWED_FILES,
                          token=os.environ.get("HF_TOKEN") or None)
        if _checkpoint_info(target) is None:
            raise RuntimeError(f"downloaded checkpoint {model_id} is incomplete or not a supported GPT-2 safetensors checkpoint")


if __name__ == "__main__":
    main()
