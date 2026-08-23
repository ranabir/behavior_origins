"""Repo paths, config loading, device/dtype resolution.

Adapted from the precursor's `src/utils.py` (see docs/00_provenance.md). Changes: config and
registry moved under configs/; device/dtype resolution is HuggingFace-only (TransformerLens is
not a dependency of this project).
"""
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent


def get_root() -> Path:
    return ROOT


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or ROOT / "configs" / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def load_model_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    path = registry_path or ROOT / "configs" / "model_registry.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def safe_model_name(model_name: str) -> str:
    """`allenai/OLMo-2-0425-1B-SFT` -> `allenai_OLMo-2-0425-1B-SFT` (safe for filenames)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model_name)


def resolve_device(device_str: str = "auto"):
    import torch
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_str: str = "auto", default: str = "float32"):
    import torch
    name = default if dtype_str == "auto" else dtype_str
    return {"float32": torch.float32, "float16": torch.float16,
            "bfloat16": torch.bfloat16}[name]


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def tables_dir() -> Path:
    return ensure_dir(ROOT / "results" / "tables")


def figures_dir() -> Path:
    return ensure_dir(ROOT / "results" / "figures")


def samples_dir() -> Path:
    return ensure_dir(ROOT / "results" / "samples")


def precursor_tables_dir() -> Path:
    """Frozen precursor result tables. Read only — never write here."""
    return ROOT / "results" / "precursor" / "tables"


def activations_dir() -> Path:
    return ensure_dir(ROOT / "artifacts" / "activations")
