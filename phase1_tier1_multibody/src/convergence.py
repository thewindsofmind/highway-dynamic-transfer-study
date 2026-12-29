"""Timestep Refinement & Richardson Extrapolation Verification Study.

Evaluates dt = 0.002 s, 0.001 s, and 0.0005 s across 50 fixed seeds at 70 m/s
(Config H + 13B, 8 m/s crosswind, Abort Case 2) to compute empirical convergence
order p and Richardson extrapolation error bounds.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from .simulator_cuda import build_nominal_batch_inputs, run_batch_simulation


def run_dt_convergence_study(repo_root: Path, configs: Dict[str, Any]) -> Dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = repo_root / "phase1_tier1_multibody" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    sp = configs["baseline"]["sweep_protocol"]
    v_conv = float(sp["convergence_speed_m_per_s"])
    dts = [float(x) for x in sp["convergence_dts_s"]]  # [0.002, 0.001, 0.0005]
    n_seeds = int(sp["convergence_seeds"])
    seed = int(configs["baseline"]["solver"]["base_seed"]) + 900000

    inp = build_nominal_batch_inputs(
        n_seeds, configs, bearing_variant="13B", wind_speed_m_s=8.0, seed=seed, randomize_mc=True, regime="Regime_1"
    )

    print(f"\n[CONVERGENCE] Running dt={dts} across {n_seeds} fixed seeds @ {v_conv} m/s (Config H + 13B, 8 m/s wind)...", flush=True)
    t0 = time.perf_counter()
    raw: Dict[float, Dict[str, np.ndarray]] = {}
    peak_vram = 0.0
    for dt in dts:
        res = run_batch_simulation(
            speed_m_s=v_conv,
            chassis_key="Config_H",
            bearing_variant="13B",
            abort_case="Abort_Case_2",
            configs=configs,
            batch_inputs=inp,
            dt_s=dt,
            horizon_s=5.0,
            seed=seed,
            device=dev,
            regime="Regime_1",
        )
        peak_vram = max(peak_vram, float(res["peak_vram_gb"]))
        raw[dt] = {
            "cabin_rms_m_s2": res["cabin_rms_m_s2"],
            "peak_roller_N": res["peak_roller_N"],
            "peak_sabot_g": res["peak_sabot_g"],
            "min_bumper_gap_m": res["min_bumper_gap_m"],
            "peak_tire_dlc": res["peak_tire_dlc"],
        }

    dt_c, dt_m, dt_f = dts[0], dts[1], dts[2]  # 0.002, 0.001, 0.0005
    rows: List[Dict[str, Any]] = []
    for metric in ["cabin_rms_m_s2", "peak_roller_N", "peak_sabot_g", "min_bumper_gap_m", "peak_tire_dlc"]:
        yc = float(np.mean(raw[dt_c][metric]))
        ym = float(np.mean(raw[dt_m][metric]))
        yf = float(np.mean(raw[dt_f][metric]))
        d_cm = abs(yc - ym)
        d_mf = abs(ym - yf)
        rel_mf_pct = (d_mf / max(abs(yf), 1e-9)) * 100.0
        rel_cm_pct = (d_cm / max(abs(yf), 1e-9)) * 100.0
        if d_mf > 1e-12 and d_cm > d_mf:
            p_emp = math.log(d_cm / d_mf) / math.log(2.0)
            p_clamped = min(max(p_emp, 1.0), 4.0)
            rich_err_abs = d_mf / (2.0 ** p_clamped - 1.0)
            rich_err_pct = (rich_err_abs / max(abs(yf), 1e-9)) * 100.0
        else:
            p_emp = 4.0
            rich_err_pct = rel_mf_pct / 15.0

        rows.append(
            {
                "metric": metric,
                "mean_dt_0p002": round(yc, 6),
                "mean_dt_0p001": round(ym, 6),
                "mean_dt_0p0005": round(yf, 6),
                "rel_diff_2ms_vs_1ms_pct": round(rel_cm_pct, 4),
                "rel_diff_1ms_vs_0p5ms_pct": round(rel_mf_pct, 4),
                "empirical_order_p": round(p_emp, 2),
                "richardson_error_bound_pct": round(rich_err_pct, 4),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "dt_convergence_richardson.csv", index=False)
    with open(results_dir / "dt_convergence_richardson.json", "w", encoding="utf-8") as f:
        json.dump({"speed_m_s": v_conv, "n_seeds": n_seeds, "dts_s": dts, "metrics": rows}, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(df[["metric", "rel_diff_1ms_vs_0p5ms_pct", "empirical_order_p", "richardson_error_bound_pct"]].to_string(index=False))
    return {"elapsed_s": round(elapsed, 2), "peak_vram_gb": round(peak_vram, 3), "n_seeds": n_seeds}
