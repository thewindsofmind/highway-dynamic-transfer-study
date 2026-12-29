"""Top-level CLI orchestrator for highway-dynamic-transfer-study (Phase 1 / Tier 1).

Usage examples:
  python run_phase1.py --screen --verify
  python run_phase1.py --full-sweep --sobol --convergence --export-handoff --build-paper
  python run_phase1.py --all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from phase1_tier1_multibody.scripts.trade_space_screening import run_screening
from phase1_tier1_multibody.src.config_loader import apply_hardware_guardrails, load_all_configs
from phase1_tier1_multibody.src.provenance import update_provenance_manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 (Tier 1) Method 13 Highway Dynamic Transfer Study CLI")
    p.add_argument("--screen", action="store_true", help="Run analytical 14-method trade-space screening (Table 1)")
    p.add_argument("--verify", action="store_true", help="Run mandatory 8-gate pytest verification suite")
    p.add_argument("--full-sweep", action="store_true", help="Run GPU-batched V_max speed envelope sweeps + curve ablation")
    p.add_argument("--sobol", action="store_true", help="Run chunked Saltelli Sobol global sensitivity analysis")
    p.add_argument("--convergence", action="store_true", help="Run dt = 0.002/0.001/0.0005 s Richardson convergence study")
    p.add_argument("--export-handoff", action="store_true", help="Export 6 critical corner cases for Tier 2 CFD & Tier 3 FSI")
    p.add_argument("--build-paper", action="store_true", help="Build 6 vector figures, IEEEtran manuscript, and BibTeX")
    p.add_argument("--all", action="store_true", help="Run all Phase 1 stages end-to-end")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    configs = load_all_configs(repo_root)
    bl = configs["baseline"]
    apply_hardware_guardrails(
        torch_num_threads=int(bl["solver"]["torch_num_threads"]),
        seed=int(bl["solver"]["base_seed"]),
    )

    run_all = args.all
    if not any(
        [args.screen, args.verify, args.full_sweep, args.sobol, args.convergence, args.export_handoff, args.build_paper, run_all]
    ):
        print("No stage flags provided. Use --help to inspect options.")
        return 1

    if args.screen or run_all:
        t0 = time.perf_counter()
        df = run_screening(repo_root)
        elapsed = time.perf_counter() - t0
        print(f"\n[SCREEN] Table 1 exported ({len(df)} methods) in {elapsed:.2f} s.")
        print(df[["method_id", "name", "vmax_calm_m_s", "vmax_crosswind_m_s", "tier1_selected"]].to_string(index=False))
        update_provenance_manifest(repo_root, "screen", {"wall_clock_s": round(elapsed, 3), "n_methods": len(df)})

    if args.verify or run_all:
        t0 = time.perf_counter()
        test_path = repo_root / "phase1_tier1_multibody" / "tests" / "test_method13_physics.py"
        res = subprocess.run([sys.executable, "-m", "pytest", "-v", "-s", str(test_path)], cwd=str(repo_root))
        elapsed = time.perf_counter() - t0
        update_provenance_manifest(
            repo_root, "verify", {"wall_clock_s": round(elapsed, 3), "pytest_exit_code": res.returncode}
        )
        if res.returncode != 0:
            print(f"[VERIFY] FAILED with exit code {res.returncode}.")
            return res.returncode

    if args.full_sweep or run_all:
        from phase1_tier1_multibody.src.experiments import run_full_envelope_sweeps

        t0 = time.perf_counter()
        summary = run_full_envelope_sweeps(repo_root, configs)
        elapsed = time.perf_counter() - t0
        update_provenance_manifest(repo_root, "full_sweep", {"wall_clock_s": round(elapsed, 3), **summary})

    if args.sobol or run_all:
        from phase1_tier1_multibody.src.sobol_analysis import run_saltelli_sobol_study

        t0 = time.perf_counter()
        summary = run_saltelli_sobol_study(repo_root, configs)
        elapsed = time.perf_counter() - t0
        update_provenance_manifest(repo_root, "sobol", {"wall_clock_s": round(elapsed, 3), **summary})

    if args.convergence or run_all:
        from phase1_tier1_multibody.src.convergence import run_dt_convergence_study

        t0 = time.perf_counter()
        summary = run_dt_convergence_study(repo_root, configs)
        elapsed = time.perf_counter() - t0
        update_provenance_manifest(repo_root, "convergence", {"wall_clock_s": round(elapsed, 3), **summary})

    if args.export_handoff or run_all:
        from phase1_tier1_multibody.src.handoff_exporter import export_tier2_tier3_handoffs

        t0 = time.perf_counter()
        summary = export_tier2_tier3_handoffs(repo_root, configs)
        elapsed = time.perf_counter() - t0
        update_provenance_manifest(repo_root, "export_handoff", {"wall_clock_s": round(elapsed, 3), **summary})

    if args.build_paper or run_all:
        from phase1_tier1_multibody.src.figures import generate_all_figures
        from phase1_tier1_multibody.src.manuscript_builder import build_manuscript_package

        t0 = time.perf_counter()
        fig_summary = generate_all_figures(repo_root, configs)
        paper_summary = build_manuscript_package(repo_root, configs)
        elapsed = time.perf_counter() - t0
        update_provenance_manifest(
            repo_root, "build_paper", {"wall_clock_s": round(elapsed, 3), **fig_summary, **paper_summary}
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
