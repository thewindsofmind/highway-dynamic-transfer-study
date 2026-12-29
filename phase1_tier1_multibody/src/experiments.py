"""Unified Three-Regime V_max Speed Envelope Sweep, Wilson CIs, Curve Ablation, and Phase Curves.

Executes:
  - Regime 1: Intact Highway Baseline (RF V2V + RTK-GNSS, ISO 8608 Class A, mu = 0.95)
              Config P/H x Bearing 13A/13B x Wind 0/8 m/s x Abort Cases 1/2/3 + R=1,500 m curve ablation
  - Regime 2: Intact Strategic Expressway (EW-Resilient Optical Link 5 ms / 15 ms diff lag, 2 mm fiducial, Class A, mu = 0.95)
              Config P+13B & Config H+13B x Wind 0/8 m/s x Abort Cases 1/2/3
  - Regime 3: Degraded & Rough Theater MSRs (Optical Link, mu = 0.70, friction-scaled braking 6.2/5.0/6.2 m/s^2)
              Tier 3A (Class B, Gd_n0=64e-6, IRI~4.3) & Tier 3B (Class C, Gd_n0=256e-6, IRI~8.6)
              Config P+13B & Config H+13B x Wind 0/8 m/s x Abort Cases 1/2/3
  - Disaggregated Speed-vs-Failure-Probability Phase Curves (15-85 m/s in 5 m/s steps)
  - H1 Vertical NVH & Tire DLC sqrt(V) Scaling Verification Sweep (30-70 m/s)
  - 100 Hz Diagnostic Time-Series Traces at V_max and V_max + 2.5 m/s
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .road_iso8608 import generate_iso8608_dual_track_batch
from .simulator_cuda import (
    BatchScenarioInputs,
    build_nominal_batch_inputs,
    run_batch_simulation,
)

FAILURE_MODE_PRIORITY = [
    "collision",
    "ejection",
    "tire_speed",
    "binding_shock",
    "aero_lift",
    "tire_dlc_slip",
    "lane_yaw",
    "nvh_upper",
    "sabot_rugged",
]


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Exact Wilson score 95% confidence interval for binomial proportion k/n."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return p, max(0.0, center - half), min(1.0, center + half)


def classify_first_failure_modes(fail_flags: Dict[str, np.ndarray], bsz: int) -> Dict[str, float]:
    """Disaggregate failure probabilities by priority-ordered first limiting failure mode."""
    claimed = np.zeros(bsz, dtype=bool)
    probs: Dict[str, float] = {}
    for mode in FAILURE_MODE_PRIORITY:
        arr = np.asarray(fail_flags[mode], dtype=bool)
        first_hit = arr & (~claimed)
        probs[mode] = float(np.mean(first_hit))
        claimed |= first_hit
    probs["pass"] = float(np.mean(~claimed))
    return probs


def evaluate_pass_criteria(
    res: Dict[str, Any], abort_case: str | None, regime: str = "Regime_1"
) -> Tuple[bool, int, Dict[str, float]]:
    """Evaluate hard V_max acceptance criteria.

    - Regimes 1 & 2 (intact highway / expressway): full manned ISO 2631-1 <= 0.63 m/s^2 + all safety/tire/lane/containment bounds.
    - Regimes 3A & 3B (unmanned contested theater MSRs): all physical safety, zero-collision, zero-ejection,
      tire DLC <= 0.30, slip <= 4 deg, lane <= 0.25 m, yaw <= 3 deg/s, binding/stroke, and <= 50 g containment bounds
      (manned occupant 0.63 m/s^2 comfort bound is tracked and reported separately in Table 4).
    """
    ff = res["fail_flags"]
    bsz = int(res["batch_size"])
    collisions = int(np.sum(ff["collision"]))
    ejections = int(np.sum(ff["ejection"]))

    if regime in ("Regime_3A", "Regime_3B"):
        unmanned_fail = (
            ff["collision"]
            | ff["ejection"]
            | ff["tire_speed"]
            | ff["binding_shock"]
            | ff["aero_lift"]
            | ff["tire_dlc_slip"]
            | ff["lane_yaw"]
            | ff["sabot_rugged"]
        )
        n_pass = int(np.sum(~unmanned_fail))
        # Disaggregate excluding manned comfort NVH for unmanned Regime 3
        claimed = np.zeros(bsz, dtype=bool)
        mode_probs: Dict[str, float] = {}
        for mode in FAILURE_MODE_PRIORITY:
            if mode == "nvh_upper":
                mode_probs[mode] = 0.0
                continue
            arr = np.asarray(ff[mode], dtype=bool)
            first_hit = arr & (~claimed)
            mode_probs[mode] = float(np.mean(first_hit))
            claimed |= first_hit
        mode_probs["pass"] = float(np.mean(~claimed))
    else:
        any_fail = ff["any_rugged"] if (abort_case is not None and abort_case != "None") else ff["any_delicate"]
        n_pass = int(np.sum(~any_fail))
        mode_probs = classify_first_failure_modes(ff, bsz)

    pass_rate = n_pass / max(bsz, 1)
    passed = (collisions == 0) and (ejections == 0) and (pass_rate >= 0.995)
    return passed, n_pass, mode_probs


def _dominant_failure_mode(mode_probs: Dict[str, float]) -> str:
    best_mode = "none"
    best_p = 0.0
    for m in FAILURE_MODE_PRIORITY:
        p = mode_probs.get(m, 0.0)
        if p > best_p:
            best_p = p
            best_mode = m
    return best_mode


def _precompute_road_packed(
    batch_inputs: BatchScenarioInputs,
    configs: Dict[str, Any],
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    bl = configs["baseline"]
    road_cfg = bl["road_iso8608_class_a"]
    rd = generate_iso8608_dual_track_batch(
        batch_size=int(batch_inputs.gd_n0_m3.shape[0]),
        gd_n0_batch=batch_inputs.gd_n0_m3,
        length_m=float(road_cfg["highway_length_m"]),
        dx_m=float(road_cfg["spatial_dx_m"]),
        waviness_w=float(road_cfg["waviness_w"]),
        wavelength_min_m=float(road_cfg["wavelength_min_m"]),
        wavelength_max_m=float(road_cfg["wavelength_max_m"]),
        track_width_m=float(bl["vehicle_common"]["track_width_m"]),
        coherence_rho=float(road_cfg["track_coherence_rho"]),
        contact_patch_length_m=float(road_cfg["contact_patch_length_m"]),
        seed=seed,
        device=device,
        dtype=torch.float32,
    )
    packed = torch.stack([rd["z_left"], rd["z_right"], rd["dzdx_left"], rd["dzdx_right"]], dim=-1).contiguous()
    del rd
    return packed


def _search_single_scenario(
    scenario_id: str,
    regime: str,
    chassis_key: str,
    bearing_variant: str,
    wind_speed_m_s: float,
    abort_case: str,
    road_curve_radius_m: Optional[float],
    v_min: float,
    v_max_bound: float,
    v_hint: float,
    configs: Dict[str, Any],
    base_seed: int,
    device: torch.device,
    capture_diagnostic_traces: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], float]:
    """Bracketed 5 m/s coarse + 0.5 m/s binary V_max search (N=500) + N=1,000 confirmation."""
    bsz = int(configs["baseline"]["solver"]["batch_size"])
    peak_vram = 0.0

    # Build N=500 search batch & precompute GPU spatial road once for Common Random Numbers
    inp_search = build_nominal_batch_inputs(
        bsz, configs, bearing_variant, wind_speed_m_s, seed=base_seed, randomize_mc=True, regime=regime
    )
    road_search = _precompute_road_packed(inp_search, configs, base_seed, device)

    cache_eval: Dict[float, Tuple[bool, int, Dict[str, float], Dict[str, Any]]] = {}

    def eval_v(v: float) -> Tuple[bool, int, Dict[str, float], Dict[str, Any]]:
        nonlocal peak_vram
        vr = round(float(v), 2)
        if vr in cache_eval:
            return cache_eval[vr]
        res = run_batch_simulation(
            speed_m_s=vr,
            chassis_key=chassis_key,
            bearing_variant=bearing_variant,
            abort_case=abort_case,
            configs=configs,
            batch_inputs=inp_search,
            road_curve_radius_m=road_curve_radius_m,
            seed=base_seed,
            device=device,
            regime=regime,
            precomputed_road_packed=road_search,
        )
        peak_vram = max(peak_vram, float(res["peak_vram_gb"]))
        ok, n_ok, probs = evaluate_pass_criteria(res, abort_case, regime=regime)
        # Keep only compact scalar summaries in cache to minimize RAM
        compact = {
            "cabin_rms_mean": float(np.mean(res["cabin_rms_m_s2"])),
            "cabin_rms_p99": float(np.percentile(res["cabin_rms_m_s2"], 99)),
            "tire_dlc_p99": float(np.percentile(res["peak_tire_dlc"], 99)),
            "slip_deg_p99": float(np.percentile(res["peak_slip_deg"], 99)),
            "sabot_g_p99": float(np.percentile(res["peak_sabot_g"], 99)),
            "gimbal_deg_p99": float(np.percentile(res["peak_gimbal_deg"], 99)),
            "roller_N_p99": float(np.percentile(res["peak_roller_N"], 99)),
            "binding_N_p99": float(np.percentile(res["peak_binding_N"], 99)),
            "min_gap_min": float(np.min(res["min_bumper_gap_m"])),
            "collisions": int(np.sum(res["fail_flags"]["collision"])),
            "ejections": int(np.sum(res["fail_flags"]["ejection"])),
        }
        cache_eval[vr] = (ok, n_ok, probs, compact)
        return cache_eval[vr]

    # Step 1: 5 m/s coarse bracket search starting from rounded v_hint
    coarse_grid = [round(v_min + 5.0 * k, 1) for k in range(int(round((v_max_bound - v_min) / 5.0)) + 1)]
    idx_hint = int(np.argmin([abs(g - v_hint) for g in coarse_grid]))
    v_cur = coarse_grid[idx_hint]
    ok_cur, _, probs_cur, _ = eval_v(v_cur)

    lo_v: Optional[float] = None
    hi_v: Optional[float] = None
    fail_probs_above: Dict[str, float] = probs_cur

    if ok_cur:
        lo_v = v_cur
        # Step upward in 5 m/s steps until failure or v_max_bound
        for idx in range(idx_hint + 1, len(coarse_grid)):
            vg = coarse_grid[idx]
            ok_g, _, probs_g, _ = eval_v(vg)
            if ok_g:
                lo_v = vg
            else:
                hi_v = vg
                fail_probs_above = probs_g
                break
    else:
        hi_v = v_cur
        fail_probs_above = probs_cur
        # Step downward in 5 m/s steps until pass or below v_min
        for idx in range(idx_hint - 1, -1, -1):
            vg = coarse_grid[idx]
            ok_g, _, probs_g, _ = eval_v(vg)
            if ok_g:
                lo_v = vg
                break
            else:
                hi_v = vg
                fail_probs_above = probs_g

    # Step 2: 0.5 m/s binary refinement inside [lo_v, hi_v]
    if lo_v is None:
        v_discovered = 0.0
        first_limiter = _dominant_failure_mode(fail_probs_above)
    elif hi_v is None:
        v_discovered = lo_v
        first_limiter = "upper_sweep_bound"
    else:
        left, right = lo_v, hi_v
        while (right - left) > 0.501:
            mid = round(((left + right) / 2.0) * 2.0) / 2.0  # snap to 0.5 m/s grid
            if mid <= left:
                mid = left + 0.5
            if mid >= right:
                break
            ok_m, _, probs_m, _ = eval_v(mid)
            if ok_m:
                left = mid
            else:
                right = mid
                fail_probs_above = probs_m
        v_discovered = left
        first_limiter = _dominant_failure_mode(fail_probs_above)

    del road_search
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 3: N = 1,000 Confirmation (two independent 500-seed CUDA chunks) at v_discovered
    confirm_v = v_discovered
    traces_bundle: Optional[Dict[str, Any]] = None

    if confirm_v > 0.0:
        for attempt in range(6):
            total_pass = 0
            total_n = 0
            total_coll = 0
            total_ejec = 0
            total_nvh_0315_ok = 0
            total_nvh_063_ok = 0
            total_delicate_ok = 0
            total_rugged_ok = 0
            all_cabin_rms, all_dlc, all_slip, all_sabot_g = [], [], [], []
            all_gimbal, all_roller, all_bind, all_midspan, all_recoil = [], [], [], [], []
            all_min_gap, all_heave, all_pitch, all_roll, all_rel_lat, all_fshed = [], [], [], [], [], []
            trace_vmax = None

            for chunk_i in range(2):
                c_seed = base_seed + 10000 + chunk_i * 5000
                inp_c = build_nominal_batch_inputs(
                    bsz, configs, bearing_variant, wind_speed_m_s, seed=c_seed, randomize_mc=True, regime=regime
                )
                res_c = run_batch_simulation(
                    speed_m_s=confirm_v,
                    chassis_key=chassis_key,
                    bearing_variant=bearing_variant,
                    abort_case=abort_case,
                    configs=configs,
                    batch_inputs=inp_c,
                    road_curve_radius_m=road_curve_radius_m,
                    seed=c_seed,
                    device=device,
                    regime=regime,
                    record_traces=(capture_diagnostic_traces and chunk_i == 0),
                )
                peak_vram = max(peak_vram, float(res_c["peak_vram_gb"]))
                if capture_diagnostic_traces and chunk_i == 0:
                    trace_vmax = res_c["traces_100hz"]

                ff = res_c["fail_flags"]
                ok_c, n_ok_c, _ = evaluate_pass_criteria(res_c, abort_case, regime=regime)
                total_pass += n_ok_c
                total_n += bsz
                total_coll += int(np.sum(ff["collision"]))
                total_ejec += int(np.sum(ff["ejection"]))
                total_nvh_0315_ok += int(np.sum(~ff["nvh_comfort"]))
                total_nvh_063_ok += int(np.sum(~ff["nvh_upper"]))
                total_delicate_ok += int(np.sum(~ff["sabot_delicate"]))
                total_rugged_ok += int(np.sum(~ff["sabot_rugged"]))

                all_cabin_rms.append(res_c["cabin_rms_m_s2"])
                all_dlc.append(res_c["peak_tire_dlc"])
                all_slip.append(res_c["peak_slip_deg"])
                all_sabot_g.append(res_c["peak_sabot_g"])
                all_gimbal.append(res_c["peak_gimbal_deg"])
                all_roller.append(res_c["peak_roller_N"])
                all_bind.append(res_c["peak_binding_N"])
                all_midspan.append(res_c["peak_midspan_Nm"])
                all_recoil.append(res_c["peak_recoil_N"])
                all_min_gap.append(res_c["min_bumper_gap_m"])
                all_heave.append(res_c["max_lead_heave_m"])
                all_pitch.append(res_c["max_lead_pitch_deg"])
                all_roll.append(res_c["max_lead_roll_deg"])
                all_rel_lat.append(res_c["max_rel_lat_m"])
                all_fshed.append(res_c["f_shed_hz"])

            p_hat, ci_lo, ci_hi = wilson_ci(total_pass, total_n)
            if total_coll == 0 and total_ejec == 0 and p_hat >= 0.995:
                break
            confirm_v = max(v_min, round((confirm_v - 0.5) * 2.0) / 2.0)
            if attempt == 2:
                break

        # Capture 100 Hz diagnostic failure-onset trace at V_max + 2.5 m/s if requested
        if capture_diagnostic_traces:
            v_over = confirm_v + float(configs["baseline"]["sweep_protocol"]["diagnostic_delta_v_m_per_s"])
            inp_ov = build_nominal_batch_inputs(
                16, configs, bearing_variant, wind_speed_m_s, seed=base_seed + 99999, randomize_mc=True, regime=regime
            )
            res_ov = run_batch_simulation(
                speed_m_s=v_over,
                chassis_key=chassis_key,
                bearing_variant=bearing_variant,
                abort_case=abort_case,
                configs=configs,
                batch_inputs=inp_ov,
                road_curve_radius_m=road_curve_radius_m,
                seed=base_seed + 99999,
                device=device,
                regime=regime,
                record_traces=True,
                trace_seed_idx=0,
            )
            traces_bundle = {
                "scenario_id": scenario_id,
                "v_max_m_s": confirm_v,
                "v_over_m_s": v_over,
                "trace_at_vmax": trace_vmax,
                "trace_at_vmax_plus_2p5": res_ov["traces_100hz"],
            }

        cat = lambda lst: np.concatenate(lst)
        row = {
            "scenario_id": scenario_id,
            "regime": regime,
            "chassis": chassis_key,
            "bearing": bearing_variant,
            "wind_m_s": wind_speed_m_s,
            "abort_case": abort_case,
            "curve_radius_m": road_curve_radius_m if road_curve_radius_m is not None else 0.0,
            "v_max_m_s": confirm_v,
            "v_max_mph": round(confirm_v * 2.236936, 1),
            "confirm_n": total_n,
            "confirm_pass": total_pass,
            "pass_rate": round(p_hat, 5),
            "wilson_ci95_lo": round(ci_lo, 5),
            "wilson_ci95_hi": round(ci_hi, 5),
            "collisions": total_coll,
            "uncontained_ejections": total_ejec,
            "containment_rate": round(1.0 - total_ejec / max(total_n, 1), 5),
            "first_limiting_mode": first_limiter,
            "nvh_rms_mean_m_s2": round(float(np.mean(cat(all_cabin_rms))), 4),
            "nvh_rms_p99_m_s2": round(float(np.percentile(cat(all_cabin_rms), 99)), 4),
            "nvh_0315_pass_rate": round(total_nvh_0315_ok / max(total_n, 1), 4),
            "nvh_0630_pass_rate": round(total_nvh_063_ok / max(total_n, 1), 4),
            "tire_dlc_p99": round(float(np.percentile(cat(all_dlc), 99)), 4),
            "slip_deg_p99": round(float(np.percentile(cat(all_slip), 99)), 3),
            "sabot_g_p99": round(float(np.percentile(cat(all_sabot_g), 99)), 2),
            "parcel_15g_pass_rate": round(total_delicate_ok / max(total_n, 1), 4),
            "parcel_50g_pass_rate": round(total_rugged_ok / max(total_n, 1), 4),
            "gimbal_deg_p99": round(float(np.percentile(cat(all_gimbal), 99)), 3),
            "roller_N_p99": round(float(np.percentile(cat(all_roller), 99)), 1),
            "binding_N_p99": round(float(np.percentile(cat(all_bind), 99)), 1),
            "midspan_Nm_p99": round(float(np.percentile(cat(all_midspan), 99)), 1),
            "recoil_N_p99": round(float(np.percentile(cat(all_recoil), 99)), 1),
            "min_gap_m": round(float(np.min(cat(all_min_gap))), 4),
            "p99_lead_heave_m": round(float(np.percentile(cat(all_heave), 99)), 4),
            "p99_lead_pitch_deg": round(float(np.percentile(cat(all_pitch), 99)), 3),
            "p99_lead_roll_deg": round(float(np.percentile(cat(all_roll), 99)), 3),
            "p99_rel_lat_m": round(float(np.percentile(cat(all_rel_lat), 99)), 4),
            "strouhal_hz_mean": round(float(np.mean(cat(all_fshed))), 2),
        }
    else:
        # Failed even at v_min (e.g., severe Class C passive NVH or low-speed binding)
        ok_min, n_ok_min, probs_min, comp_min = eval_v(v_min)
        p_hat, ci_lo, ci_hi = wilson_ci(n_ok_min, bsz)
        row = {
            "scenario_id": scenario_id,
            "regime": regime,
            "chassis": chassis_key,
            "bearing": bearing_variant,
            "wind_m_s": wind_speed_m_s,
            "abort_case": abort_case,
            "curve_radius_m": road_curve_radius_m if road_curve_radius_m is not None else 0.0,
            "v_max_m_s": 0.0,
            "v_max_mph": 0.0,
            "confirm_n": bsz,
            "confirm_pass": n_ok_min,
            "pass_rate": round(p_hat, 5),
            "wilson_ci95_lo": round(ci_lo, 5),
            "wilson_ci95_hi": round(ci_hi, 5),
            "collisions": comp_min["collisions"],
            "uncontained_ejections": comp_min["ejections"],
            "containment_rate": round(1.0 - comp_min["ejections"] / max(bsz, 1), 5),
            "first_limiting_mode": first_limiter,
            "nvh_rms_mean_m_s2": round(comp_min["cabin_rms_mean"], 4),
            "nvh_rms_p99_m_s2": round(comp_min["cabin_rms_p99"], 4),
            "nvh_0315_pass_rate": 0.0,
            "nvh_0630_pass_rate": 0.0,
            "tire_dlc_p99": round(comp_min["tire_dlc_p99"], 4),
            "slip_deg_p99": round(comp_min["slip_deg_p99"], 3),
            "sabot_g_p99": round(comp_min["sabot_g_p99"], 2),
            "gimbal_deg_p99": round(comp_min["gimbal_deg_p99"], 3),
            "roller_N_p99": round(comp_min["roller_N_p99"], 1),
            "binding_N_p99": round(comp_min["binding_N_p99"], 1),
            "midspan_Nm_p99": 0.0,
            "recoil_N_p99": 0.0,
            "min_gap_m": round(comp_min["min_gap_min"], 4),
            "p99_lead_heave_m": 0.0,
            "p99_lead_pitch_deg": 0.0,
            "p99_lead_roll_deg": 0.0,
            "p99_rel_lat_m": 0.0,
            "strouhal_hz_mean": 0.0,
        }

    return row, traces_bundle, peak_vram


def build_unified_scenario_list() -> List[Dict[str, Any]]:
    """Build complete three-regime operational matrix + R=1,500 m highway curve ablation."""
    scenarios: List[Dict[str, Any]] = []

    # REGIME 1: Intact Highway Baseline (RF V2V + RTK-GNSS, Class A, mu=0.95)
    for ch in ["Config_P", "Config_H"]:
        for br in ["13A", "13B"]:
            for wind in [0.0, 8.0]:
                for ab in ["Abort_Case_1", "Abort_Case_2", "Abort_Case_3"]:
                    if ab == "Abort_Case_1":
                        hint = 35.0
                    elif ab == "Abort_Case_3":
                        hint = 30.0
                    elif br == "13A" and wind > 0.0:
                        hint = 50.0 if ch == "Config_P" else 55.0
                    elif ch == "Config_P":
                        hint = 55.0 if wind > 0.0 else 60.0
                    else:
                        hint = 70.0 if wind > 0.0 else 75.0
                    capture = (
                        (ch == "Config_P" and br == "13B" and wind == 8.0 and ab == "Abort_Case_2")
                        or (ch == "Config_H" and br == "13B" and wind == 8.0 and ab == "Abort_Case_2")
                        or (ch == "Config_H" and br == "13A" and wind == 8.0 and ab == "Abort_Case_2")
                        or (ch == "Config_H" and br == "13B" and wind == 0.0 and ab == "Abort_Case_1")
                    )
                    scenarios.append(
                        {
                            "id": f"R1_{ch}_{br}_W{int(wind)}_{ab}",
                            "regime": "Regime_1",
                            "chassis": ch,
                            "bearing": br,
                            "wind": wind,
                            "abort": ab,
                            "curve_R": None,
                            "v_min": 15.0,
                            "v_max": 90.0,
                            "v_hint": hint,
                            "capture_trace": capture,
                        }
                    )

    # REGIME 1 CURVE ABLATION: R = 1,500 m gentle curve on Config P + 13B and Config H + 13B
    for ch in ["Config_P", "Config_H"]:
        for wind in [0.0, 8.0]:
            scenarios.append(
                {
                    "id": f"R1_Curve1500_{ch}_13B_W{int(wind)}_Abort_Case_2",
                    "regime": "Regime_1",
                    "chassis": ch,
                    "bearing": "13B",
                    "wind": wind,
                    "abort": "Abort_Case_2",
                    "curve_R": 1500.0,
                    "v_min": 15.0,
                    "v_max": 90.0,
                    "v_hint": 55.0 if ch == "Config_P" else 65.0,
                    "capture_trace": (ch == "Config_H" and wind == 8.0),
                }
            )

    # REGIME 2: Intact Strategic Expressway (EW-Resilient Optical Link, Class A, mu=0.95)
    for ch in ["Config_P", "Config_H"]:
        for wind in [0.0, 8.0]:
            for ab in ["Abort_Case_1", "Abort_Case_2", "Abort_Case_3"]:
                hint = 60.0 if ch == "Config_P" else 75.0
                capture = (ch == "Config_H" and wind == 8.0 and ab == "Abort_Case_1")
                scenarios.append(
                    {
                        "id": f"R2_Optical_{ch}_13B_W{int(wind)}_{ab}",
                        "regime": "Regime_2",
                        "chassis": ch,
                        "bearing": "13B",
                        "wind": wind,
                        "abort": ab,
                        "curve_R": None,
                        "v_min": 15.0,
                        "v_max": 90.0,
                        "v_hint": hint,
                        "capture_trace": capture,
                    }
                )

    # REGIME 3A & 3B: Degraded Class B & Rough Class C Contested Theater MSRs (Optical Link, mu=0.70)
    for reg, hint_base in [("Regime_3A", 45.0), ("Regime_3B", 30.0)]:
        for ch in ["Config_P", "Config_H"]:
            for wind in [0.0, 8.0]:
                for ab in ["Abort_Case_1", "Abort_Case_2", "Abort_Case_3"]:
                    capture = (reg == "Regime_3B" and ch == "Config_H" and wind == 8.0 and ab == "Abort_Case_2")
                    h_use = hint_base if ch == "Config_H" else max(20.0, hint_base - 5.0)
                    scenarios.append(
                        {
                            "id": f"{reg}_Optical_{ch}_13B_W{int(wind)}_{ab}",
                            "regime": reg,
                            "chassis": ch,
                            "bearing": "13B",
                            "wind": wind,
                            "abort": ab,
                            "curve_R": None,
                            "v_min": 15.0,
                            "v_max": 50.0,
                            "v_hint": h_use,
                            "capture_trace": capture,
                        }
                    )

    return scenarios


def run_full_envelope_sweeps(repo_root: Path, configs: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the complete three-regime V_max sweep matrix, phase curves, and H1 scaling check."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = repo_root / "phase1_tier1_multibody" / "results"
    ckpt_dir = results_dir / "checkpoints"
    traces_dir = results_dir / "traces_100hz"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / "envelope_sweeps_checkpoint.json"
    completed: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            completed = json.load(f)

    scenarios = build_unified_scenario_list()
    base_seed = int(configs["baseline"]["solver"]["base_seed"])
    max_vram_gb = 0.0
    t_start = time.perf_counter()

    print(f"\n[SWEEP] Starting unified 3-regime experimental matrix ({len(scenarios)} scenarios) on {dev}...")
    for idx, sc in enumerate(scenarios):
        sid = sc["id"]
        if sid in completed:
            print(f"  [{idx+1:02d}/{len(scenarios)}] {sid} -> CACHED (V_max={completed[sid]['v_max_m_s']:.1f} m/s)")
            continue
        t0 = time.perf_counter()
        row, tr_bundle, pvram = _search_single_scenario(
            scenario_id=sid,
            regime=sc["regime"],
            chassis_key=sc["chassis"],
            bearing_variant=sc["bearing"],
            wind_speed_m_s=sc["wind"],
            abort_case=sc["abort"],
            road_curve_radius_m=sc["curve_R"],
            v_min=sc["v_min"],
            v_max_bound=sc["v_max"],
            v_hint=sc["v_hint"],
            configs=configs,
            base_seed=base_seed + idx * 1000,
            device=dev,
            capture_diagnostic_traces=sc["capture_trace"],
        )
        max_vram_gb = max(max_vram_gb, pvram)
        dt_sc = time.perf_counter() - t0
        completed[sid] = row
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(completed, f, indent=2)
        if tr_bundle is not None:
            with open(traces_dir / f"{sid}_100hz.json", "w", encoding="utf-8") as tf:
                json.dump(tr_bundle, tf)
        print(
            f"  [{idx+1:02d}/{len(scenarios)}] {sid:46s} | V_max={row['v_max_m_s']:5.1f} m/s ({row['v_max_mph']:5.1f} mph) "
            f"| CI=[{row['wilson_ci95_lo']:.3f},{row['wilson_ci95_hi']:.3f}] | Limiter={row['first_limiting_mode']:13s} "
            f"| {dt_sc:.1f}s | VRAM={pvram:.2f} GB",
            flush=True,
        )

    # Export master CSV & JSON
    rows_ordered = [completed[sc["id"]] for sc in scenarios]
    df_all = pd.DataFrame(rows_ordered)
    df_all.to_csv(results_dir / "vmax_envelope_all_regimes.csv", index=False)
    with open(results_dir / "vmax_envelope_all_regimes.json", "w", encoding="utf-8") as f:
        json.dump(rows_ordered, f, indent=2)

    # Disaggregated Failure-Mode Phase Curves (15 to 85 m/s in 5 m/s steps, N=500)
    phase_path = results_dir / "failure_mode_phase_curves.json"
    if not phase_path.exists():
        print("\n[SWEEP] Running disaggregated speed-vs-failure-mode phase curves (Fig 5)...", flush=True)
        phase_configs = [
            ("R1_ConfigP_13B_W8_Abort2", "Regime_1", "Config_P", "13B", 8.0, "Abort_Case_2"),
            ("R1_ConfigH_13B_W8_Abort2", "Regime_1", "Config_H", "13B", 8.0, "Abort_Case_2"),
            ("R1_ConfigH_13A_W8_Abort2", "Regime_1", "Config_H", "13A", 8.0, "Abort_Case_2"),
            ("R1_ConfigH_13B_W0_Abort1", "Regime_1", "Config_H", "13B", 0.0, "Abort_Case_1"),
        ]
        phase_results: Dict[str, List[Dict[str, Any]]] = {}
        bsz = int(configs["baseline"]["solver"]["batch_size"])
        speeds_phase = [float(v) for v in range(15, 90, 5)]
        for p_idx, (label, reg, ch, br, wind, ab) in enumerate(phase_configs):
            p_seed = base_seed + 500000 + p_idx * 1000
            inp_p = build_nominal_batch_inputs(bsz, configs, br, wind, seed=p_seed, randomize_mc=True, regime=reg)
            road_p = _precompute_road_packed(inp_p, configs, p_seed, dev)
            curve_rows = []
            for v in speeds_phase:
                res = run_batch_simulation(
                    v, ch, br, ab, configs, inp_p, seed=p_seed, device=dev, regime=reg, precomputed_road_packed=road_p
                )
                max_vram_gb = max(max_vram_gb, float(res["peak_vram_gb"]))
                _, _, probs = evaluate_pass_criteria(res, ab, regime=reg)
                curve_rows.append({"speed_m_s": v, **probs})
            del road_p
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            phase_results[label] = curve_rows
            print(f"  Phase curve complete: {label}", flush=True)
        with open(phase_path, "w", encoding="utf-8") as f:
            json.dump(phase_results, f, indent=2)

    # H1 Vertical NVH & Tire DLC sqrt(V) scaling sweep (30, 40, 50, 60, 70 m/s, calm Class A, nominal no-abort)
    h1_path = results_dir / "h1_nvh_scaling.json"
    if not h1_path.exists():
        print("\n[SWEEP] Running Hypothesis H1 vertical NVH & tire DLC sqrt(V) scaling sweep...", flush=True)
        h1_data: Dict[str, List[Dict[str, float]]] = {}
        bsz = 250
        for ch in ["Config_P", "Config_H"]:
            h1_seed = base_seed + 700000
            inp_h1 = build_nominal_batch_inputs(bsz, configs, "13B", 0.0, seed=h1_seed, randomize_mc=True, regime="Regime_1")
            road_h1 = _precompute_road_packed(inp_h1, configs, h1_seed, dev)
            pts = []
            for v in [30.0, 40.0, 50.0, 60.0, 70.0]:
                res = run_batch_simulation(
                    v, ch, "13B", None, configs, inp_h1, seed=h1_seed, device=dev, regime="Regime_1", precomputed_road_packed=road_h1
                )
                pts.append(
                    {
                        "speed_m_s": v,
                        "cabin_rms_mean_m_s2": round(float(np.mean(res["cabin_rms_m_s2"])), 4),
                        "cabin_rms_p95_m_s2": round(float(np.percentile(res["cabin_rms_m_s2"], 95)), 4),
                        "tire_dlc_mean": round(float(np.mean(res["peak_tire_dlc"])), 4),
                        "sabot_g_mean": round(float(np.mean(res["peak_sabot_g"])), 2),
                    }
                )
            del road_h1
            h1_data[ch] = pts
        with open(h1_path, "w", encoding="utf-8") as f:
            json.dump(h1_data, f, indent=2)

    elapsed_total = time.perf_counter() - t_start
    return {
        "n_scenarios": len(scenarios),
        "peak_vram_gb": round(max_vram_gb, 3),
        "elapsed_s": round(elapsed_total, 2),
    }
