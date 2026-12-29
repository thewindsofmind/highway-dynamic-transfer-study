"""Configuration loader, deterministic seeding, and hardware discipline utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_all_configs(repo_root: Path | None = None) -> Dict[str, Any]:
    root = repo_root or get_repo_root()
    cfg_dir = root / "configs"
    with open(cfg_dir / "study_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(cfg_dir / "method13_baseline.json", "r", encoding="utf-8") as f:
        baseline = json.load(f)
    with open(cfg_dir / "method13_aero_wake.json", "r", encoding="utf-8") as f:
        aero_wake = json.load(f)
    with open(cfg_dir / "method13_boom_and_abort.json", "r", encoding="utf-8") as f:
        boom_abort = json.load(f)
    return {
        "metadata": metadata,
        "baseline": baseline,
        "aero_wake": aero_wake,
        "boom_abort": boom_abort,
        "repo_root": str(root),
    }


def apply_hardware_guardrails(torch_num_threads: int = 4, seed: int = 20260101) -> torch.device:
    """Enforce thermal CPU thread caps and deterministic seeding across libraries."""
    torch.set_num_threads(torch_num_threads)
    os.environ["OMP_NUM_THREADS"] = str(torch_num_threads)
    os.environ["MKL_NUM_THREADS"] = str(torch_num_threads)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        return torch.device("cuda")
    return torch.device("cpu")
