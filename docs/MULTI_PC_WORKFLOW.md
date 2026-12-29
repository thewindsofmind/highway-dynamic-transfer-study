# Multi-PC Development & Reproducibility Workflow

This guide defines the standard workflow for collaborating on or moving `highway-dynamic-transfer-study` across multiple Windows and Linux workstations (e.g., Lenovo Legion 5i Pro laptop and a home Linux CFD/FSI cluster) without duplicating gigabytes of virtual environments or breaking provenance.

---

## 1. Clone Cleanly (Never Copy `.venv/`)

`.venv/` is intentionally excluded by `.gitignore` because virtual environments contain OS- and path-specific binary shims. Always clone fresh from GitHub:

```bash
# HTTPS
git clone https://github.com/thewindsofmind/highway-dynamic-transfer-study.git
cd highway-dynamic-transfer-study

# Or SSH
git clone git@github.com:thewindsofmind/highway-dynamic-transfer-study.git
cd highway-dynamic-transfer-study
```

---

## 2. Recreate the Isolated Environment with `uv` (Hardlink Mode)

Install the standalone `uv` binary outside the repository (e.g., `C:\Users\<user>\Tools\uv` on Windows or `~/.local/bin/uv` on Linux) and use `UV_LINK_MODE=hardlink` so PyTorch + CUDA packages are stored once in a shared cache and hardlinked into each repo's `.venv` with zero disk duplication (falls back automatically to copy across different filesystems/partitions).

### Windows (PowerShell 5.1 / 7+)
```powershell
$env:UV_LINK_MODE = "hardlink"
$env:UV_CACHE_DIR = "$env:USERPROFILE\Tools\uv-cache"

uv venv .venv --python 3.12

# Option A: Exact pinned reproduction from environment_lock.txt (recommended for identical builds)
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple -r environment_lock.txt

# Option B: Minimal top-level install from requirements.txt
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Linux (Bash — Workstation / Cluster)
```bash
export UV_LINK_MODE=hardlink
export UV_CACHE_DIR="$HOME/.cache/uv"

uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple -r environment_lock.txt
```

Verify CUDA visibility and driver alignment:
```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

---

## 3. Mandatory Smoke Check Before Pulling Changes or Launching Sweeps

Always run the 8-gate physics, moving-frame parity, timestep convergence, and VRAM guardrail suite (`~2 min` on RTX 3070 Ti) before starting long GPU sweeps or opening a pull request:

```powershell
# Windows
.\.venv\Scripts\python.exe run_phase1.py --verify

# Linux
.venv/bin/python run_phase1.py --verify
```

All 8 gates must pass (`8 passed`, peak VRAM `< 6.0 GB`, FP32-vs-FP64 gap parity `< 0.1 mm`) before launching `--full-sweep` or `--sobol`.

---

## 4. Branching Conventions & Release Tagging

Keep `main` clean, reproducible, and verified at all times:

| Branch / Tag Pattern | Purpose | Example |
| :--- | :--- | :--- |
| `main` | Verified, publication-ready baseline | `main` |
| `feature/<scope>` | Physics extensions, new sweep regimes, CFD/FSI connectors | `feature/regime-sweeps`, `feature/tier2-openfoam` |
| `docs/<scope>` | Manuscript revisions, figure polish, README/workflow updates | `docs/paper-polish` |
| `fix/<scope>` | Bug fixes or numerical precision patches | `fix/abort-lag-calibration` |
| `v<major>.<minor>.<patch>-phase<P>-tier<T>` | Annotated immutable release tags matching paper drafts & Zenodo archives | `v1.0.1-phase1-tier1` |

### Standard Feature & Release Commands
```bash
# Start isolated work
git checkout main
git pull --ff-only
git checkout -b feature/regime-sweeps

# Verify, commit, and push branch
.venv/bin/python run_phase1.py --verify
git status
git add -A
git commit -m "feat(sweeps): add Regime 3C gravel ablation"
git push -u origin feature/regime-sweeps

# Create annotated milestone tag on verified main (always increment patch tags after Zenodo archival rather than force-moving published tags)
git checkout main
git tag -a v1.0.1-phase1-tier1 -m "Phase 1 (Tier 1) audited release: 3-regime envelopes, sanitized Sobol Table VI, 13-page IEEEtran PDF, and Zenodo metadata"
git push origin v1.0.1-phase1-tier1
```
