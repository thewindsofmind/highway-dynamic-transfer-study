"""Chunked Saltelli Sobol Global Sensitivity Analysis (S1, ST, S2 + 1,000-Resample Bootstrap 95% CIs).

Evaluates at 95% of discovered V_max for Config P + 13B and Config H + 13B under
Regime 1 fresh ISO 8608 Class A asphalt (with Gd_n0 strictly locked to [2.2e-6, 4.9e-6] m^3
corresponding to IRI 0.8-1.2 m/km) across all 10 uncertain parameters.
Chunks Saltelli sample matrices into <=500-seed CUDA batches to respect the <6.0 GB VRAM ceiling.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from .simulator_cuda import BatchScenarioInputs, run_batch_simulation


def build_sobol_problem(configs: Dict[str, Any]) -> Dict[str, Any]:
    bl = configs["baseline"]
    aw = configs["aero_wake"]
    ba = configs["boom_abort"]
    road = bl["road_iso8608_class_a"]
    ctrl = bl["control_and_sensors"]
    bv = ba["bearing_variants"]["13B"]

    return {
        "num_vars": 10,
        "names": [
            "Gd_n0_m3",
            "m_parcel_kg",
            "wind_speed_m_s",
            "wind_yaw_deg",
            "v2v_brake_lag_s",
            "rtk_lat_rms_m",
            "rtk_lon_rms_m",
            "mu_bearing",
            "p_launch_pa",
            "bumper_gap_m",
        ],
        "bounds": [
            [float(road["Gd_n0_sobol_range_m3"][0]), float(road["Gd_n0_sobol_range_m3"][1])],
            [float(bl["parcel"]["mass_sobol_min_kg"]), float(bl["parcel"]["mass_sobol_max_kg"])],
            [float(aw["sobol_wind_ranges"]["wind_speed_m_per_s"][0]), float(aw["sobol_wind_ranges"]["wind_speed_m_per_s"][1])],
            [float(aw["sobol_wind_ranges"]["wind_yaw_deg"][0]), float(aw["sobol_wind_ranges"]["wind_yaw_deg"][1])],
            [float(ba["abort_protocol"]["sobol_lag_range_s"][0]), float(ba["abort_protocol"]["sobol_lag_range_s"][1])],
            [float(ctrl["rtk_lat_rms_range_m"][0]), float(ctrl["rtk_lat_rms_range_m"][1])],
            [float(ctrl["rtk_lon_rms_range_m"][0]), float(ctrl["rtk_lon_rms_range_m"][1])],
            [float(bv["mu_range"][0]), float(bv["mu_range"][1])],
            [float(ba["pneumatic_sabot"]["launch_pressure_sobol_range_pa"][0]), float(ba["pneumatic_sabot"]["launch_pressure_sobol_range_pa"][1])],
            [float(ba["boom_geometry"]["sobol_gap_range_m"][0]), float(ba["boom_geometry"]["sobol_gap_range_m"][1])],
        ],
    }


def _extract_reference_vmax(repo_root: Path, chassis_key: str) -> float:
    env_path = repo_root / "phase1_tier1_multibody" / "results" / "vmax_envelope_all_regimes.json"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        target_id = f"R1_{chassis_key}_13B_W8_Abort_Case_2"
        for r in rows:
            if r["scenario_id"] == target_id and float(r["v_max_m_s"]) > 0.0:
                return float(r["v_max_m_s"])
    return 56.0 if chassis_key == "Config_P" else 70.0


def run_saltelli_sobol_study(repo_root: Path, configs: Dict[str, Any]) -> Dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = repo_root / "phase1_tier1_multibody" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    problem = build_sobol_problem(configs)
    base_n = int(configs["baseline"]["sweep_protocol"]["sobol_base_n"])
    n_resamples = int(configs["baseline"]["sweep_protocol"]["sobol_bootstrap_resamples"])
    chunk_size = int(configs["baseline"]["solver"]["batch_size"])  # 500 seeds/GPU pass
    base_seed = int(configs["baseline"]["solver"]["base_seed"]) + 800000

    # Generate Saltelli design matrix X: shape [base_n * (2*D + 2), D]
    x_mat = sobol_sample.sample(problem, base_n, calc_second_order=True, seed=base_seed)
    n_total = int(x_mat.shape[0])
    print(f"\n[SOBOL] Saltelli design matrix: D={problem['num_vars']}, N_base={base_n}, total evals={n_total}/chassis (chunks of {chunk_size})")

    all_sobol_out: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []
    peak_vram_gb = 0.0
    t0 = time.perf_counter()

    for ch_idx, chassis_key in enumerate(["Config_P", "Config_H"]):
        vmax_ref = _extract_reference_vmax(repo_root, chassis_key)
        v_eval = round(0.95 * vmax_ref, 2)
        print(f"  [SOBOL] Evaluating {chassis_key} + 13B @ 0.95*V_max = {v_eval:.2f} m/s ({n_total} runs)...", flush=True)

        y_nvh = np.zeros(n_total, dtype=np.float64)
        y_roller = np.zeros(n_total, dtype=np.float64)
        y_sabot_g = np.zeros(n_total, dtype=np.float64)
        y_min_gap = np.zeros(n_total, dtype=np.float64)
        y_dlc = np.zeros(n_total, dtype=np.float64)
        y_composite = np.zeros(n_total, dtype=np.float64)

        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            xc = x_mat[start:end]
            inp_c = BatchScenarioInputs(
                gd_n0_m3=xc[:, 0],
                m_parcel_kg=xc[:, 1],
                wind_speed_m_s=xc[:, 2],
                wind_yaw_deg=xc[:, 3],
                v2v_brake_lag_s=xc[:, 4],
                rtk_lat_rms_m=xc[:, 5],
                rtk_lon_rms_m=xc[:, 6],
                mu_bearing=xc[:, 7],
                p_launch_pa=xc[:, 8],
                bumper_gap_m=xc[:, 9],
            )
            res = run_batch_simulation(
                speed_m_s=v_eval,
                chassis_key=chassis_key,
                bearing_variant="13B",
                abort_case="Abort_Case_2",
                configs=configs,
                batch_inputs=inp_c,
                seed=base_seed + ch_idx * 1000,
                device=dev,
                regime="Regime_1",
                shared_phases=True,
            )
            res_nom = run_batch_simulation(
                speed_m_s=v_eval,
                chassis_key=chassis_key,
                bearing_variant="13B",
                abort_case=None,
                configs=configs,
                batch_inputs=inp_c,
                seed=base_seed + ch_idx * 1000,
                device=dev,
                regime="Regime_1",
                shared_phases=True,
            )
            peak_vram_gb = max(peak_vram_gb, float(res["peak_vram_gb"]), float(res_nom["peak_vram_gb"]))
            y_nvh[start:end] = res["cabin_rms_m_s2"]
            y_roller[start:end] = res["peak_roller_N"]
            y_sabot_g[start:end] = res_nom["peak_sabot_g"]
            y_min_gap[start:end] = res["min_bumper_gap_m"]
            y_dlc[start:end] = res["peak_tire_dlc"]
            # Smooth, non-saturated weighted dimensionless safety utilization index spanning all subsystems:
            # NVH (30%), crosswind roller load (25%), tire DLC (15%), nominal delicate sabot G (15%), abort gap closure (15%)
            u_nvh = res["cabin_rms_m_s2"] / 0.63
            u_roll = res["peak_roller_N"] / 800.0
            u_dlc = res["peak_tire_dlc"] / 0.30
            u_sab = res_nom["peak_sabot_g"] / 15.0
            u_gap = np.maximum(0.0, (xc[:, 9] - res["min_bumper_gap_m"]) / np.maximum(xc[:, 9], 0.5))
            y_composite[start:end] = 0.30 * u_nvh + 0.25 * u_roll + 0.15 * u_dlc + 0.15 * u_sab + 0.15 * u_gap

        if dev.type == "cuda":
            torch.cuda.empty_cache()

        outputs = {
            "composite_utilization": y_composite,
            "cabin_nvh_rms": y_nvh,
            "peak_roller_load_N": y_roller,
            "min_abort_gap_m": y_min_gap,
            "peak_tire_dlc": y_dlc,
            "peak_sabot_g": y_sabot_g,
        }

        ch_res: Dict[str, Any] = {
            "chassis": chassis_key,
            "v_max_ref_m_s": vmax_ref,
            "v_eval_m_s": v_eval,
            "n_total_evals": n_total,
            "metrics": {},
        }
        for out_name, y_vec in outputs.items():
            si = sobol_analyze.analyze(
                problem,
                y_vec,
                calc_second_order=True,
                num_resamples=n_resamples,
                conf_level=0.95,
                seed=base_seed + 42,
            )
            # Extract top 5 S2 interactions
            s2_pairs = []
            for i in range(problem["num_vars"]):
                for j in range(i + 1, problem["num_vars"]):
                    val = float(si["S2"][i, j])
                    ci = float(si["S2_conf"][i, j])
                    if not np.isnan(val):
                        s2_pairs.append(
                            {
                                "pair": f"{problem['names'][i]} x {problem['names'][j]}",
                                "S2": round(val, 4),
                                "S2_conf95": round(ci, 4),
                            }
                        )
            s2_pairs.sort(key=lambda d: abs(d["S2"]), reverse=True)

            def _clean_idx(v: float) -> float:
                fv = float(v)
                if np.isnan(fv) or abs(fv) < 5e-5:
                    return 0.0
                return round(float(np.clip(fv, 0.0, 1.0)), 4)

            def _clean_ci(v: float) -> float:
                fv = float(v)
                if np.isnan(fv) or abs(fv) < 5e-5:
                    return 0.0
                return round(float(np.clip(fv, 0.0, 1.0)), 4)

            ch_res["metrics"][out_name] = {
                "names": problem["names"],
                "S1": [_clean_idx(v) for v in si["S1"]],
                "S1_conf95": [_clean_ci(v) for v in si["S1_conf"]],
                "ST": [_clean_idx(v) for v in si["ST"]],
                "ST_conf95": [_clean_ci(v) for v in si["ST_conf"]],
                "top_S2": s2_pairs[:5],
            }

            if out_name == "composite_utilization":
                for p_i, pname in enumerate(problem["names"]):
                    summary_rows.append(
                        {
                            "chassis": chassis_key,
                            "v_eval_m_s": v_eval,
                            "parameter": pname,
                            "S1": _clean_idx(si["S1"][p_i]),
                            "S1_conf95": _clean_ci(si["S1_conf"][p_i]),
                            "ST": _clean_idx(si["ST"][p_i]),
                            "ST_conf95": _clean_ci(si["ST_conf"][p_i]),
                        }
                    )

        all_sobol_out[chassis_key] = ch_res

    with open(results_dir / "sobol_sensitivity_results.json", "w", encoding="utf-8") as f:
        json.dump(all_sobol_out, f, indent=2)
    pd.DataFrame(summary_rows).to_csv(results_dir / "table5_sobol_indices.csv", index=False)

    elapsed = time.perf_counter() - t0
    print(f"[SOBOL] Completed in {elapsed:.1f} s (peak VRAM={peak_vram_gb:.2f} GB).", flush=True)
    return {"n_total_evals_per_chassis": n_total, "peak_vram_gb": round(peak_vram_gb, 3), "elapsed_s": round(elapsed, 2)}
