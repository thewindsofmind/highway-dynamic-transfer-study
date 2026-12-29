"""Reproducibility & hardware provenance manifest generator."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch


def _query_nvidia_smi() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0] if len(parts) > 0 else "unknown",
            "vram_total_mib": float(parts[1]) if len(parts) > 1 else None,
            "driver_version": parts[2] if len(parts) > 2 else "unknown",
            "gpu_temp_c": float(parts[3]) if len(parts) > 3 else None,
            "gpu_power_w": float(parts[4]) if len(parts) > 4 else None,
        }
    except Exception:
        return {"gpu_name": "unavailable"}


def _query_git_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, timeout=3, stderr=subprocess.DEVNULL
        ).strip()
        return out
    except Exception:
        return "not_initialized_or_git_unavailable"


def update_provenance_manifest(
    repo_root: Path,
    stage_name: str,
    stage_metrics: Dict[str, Any],
) -> Path:
    repro_dir = repo_root / "reproducibility"
    repro_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = repro_dir / "provenance_manifest.json"

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {
            "project": "highway-dynamic-transfer-study",
            "release_tag": "v1.0-phase1-tier1",
            "author": "Andrew Dutton-Topper",
            "affiliation": "Dutton-Topper Devices",
            "stages": {},
        }

    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["git_commit"] = _query_git_hash(repo_root)
    manifest["hardware"] = {
        "machine": "Lenovo Legion 5i Pro",
        "cpu_audited": "12th Gen Intel(R) Core(TM) i7-12700H (6 P-cores + 8 E-cores)",
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": sys.version.split()[0],
        "torch_num_threads": torch.get_num_threads(),
        "cpu_max_workers": 6,
        "nvidia_smi": _query_nvidia_smi(),
    }
    manifest["libraries"] = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
    }
    manifest["stages"][stage_name] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **stage_metrics,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path
