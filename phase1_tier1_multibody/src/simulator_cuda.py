"""GPU-batched Moving-Reference-Frame RK4 Simulator for Method 13 Highway Dynamic Transfer.

Hardware & Numerical Precision Architecture (Lenovo Legion 5i Pro / RTX 3070 Ti 8 GB):
  - Moving-Reference-Frame Trick: ONLY the lead vehicle's absolute highway coordinate
    X_lead is stored as torch.float64 ([B]) for 5 km ISO 8608 spatial lookup.
    Bumper gap, twin 14-DOF states, boom loads, bearing binding, and sabot kinematics
    run in torch.float32 inside the lead moving frame (~0.24 um gap resolution,
    bypassing GeForce 1/64th FP64 throttling).
  - Reference mode (`precision_mode="global_fp64"`) integrates all states in full FP64
    in the global highway frame for Gate 2 precision parity verification.
  - On-the-fly 1000 Hz telemetry & online ISO 2631-1 IIR filtering keep peak VRAM << 6.0 GB.
  - Optional 100 Hz downsampled time-series trace capture for V_max and V_max + 2.5 m/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

from .abort_state_machine import (
    AbortParams,
    analytical_post_horizon_min_gap,
    build_abort_params,
    evaluate_abort_commands,
)
from .control_cacc_mpc import (
    V2VDelayBuffer,
    compute_cacc_longitudinal_cmd,
    compute_lateral_mpc_steer,
)
from .iso2631_filter import BatchedISO2631Filter
from .method13_boom_sabot import (
    BoomSabotParams,
    build_boom_sabot_params,
    compute_boom_aero_and_binding,
    compute_platoon_drag_reduction,
    compute_polytropic_sabot_rhs,
)
from .road_iso8608 import generate_iso8608_dual_track_batch, sample_road_at_x
from .vehicle_14dof import (
    G_ACCEL,
    VEH_STATE_DIM,
    VehicleParams,
    build_vehicle_device_cache,
    build_vehicle_params,
    static_corner_loads,
    vehicle_14dof_rhs,
)


@dataclass
class BatchScenarioInputs:
    """Per-seed parameter overrides for Monte Carlo or Saltelli Sobol batches."""

    gd_n0_m3: np.ndarray              # [B] ISO 8608 G_d(n_0 = 0.1 cyc/m)
    m_parcel_kg: np.ndarray           # [B] parcel mass (kg)
    wind_speed_m_s: np.ndarray        # [B] steady ambient wind speed (m/s)
    wind_yaw_deg: np.ndarray          # [B] wind direction (90 deg = pure crosswind)
    v2v_brake_lag_s: np.ndarray       # [B] combined V2V + abort brake lag (s)
    rtk_lat_rms_m: np.ndarray         # [B] lateral RTK-GNSS/LiDAR RMS noise (m)
    rtk_lon_rms_m: np.ndarray         # [B] longitudinal RTK-GNSS/LiDAR RMS noise (m)
    mu_bearing: np.ndarray            # [B] telescoping bearing friction coefficient
    p_launch_pa: np.ndarray           # [B] pneumatic launch gauge pressure (Pa)
    bumper_gap_m: np.ndarray          # [B] nominal bumper-to-bumper gap (m)


def build_nominal_batch_inputs(
    batch_size: int,
    configs: Dict[str, Any],
    bearing_variant: str,
    wind_speed_m_s: float,
    wind_yaw_deg: float = 90.0,
    seed: int = 20260101,
    randomize_mc: bool = True,
    regime: str = "Regime_1",
) -> BatchScenarioInputs:
    """Construct Monte Carlo batch inputs for Regime 1 (RF V2V Class A), Regime 2 (Optical Class A),
    Regime 3A (Optical Class B MSR, mu=0.70), or Regime 3B (Optical Class C Rough, mu=0.70)."""
    rng = np.random.default_rng(seed)
    bl = configs["baseline"]
    ba = configs["boom_abort"]
    road = bl["road_iso8608_class_a"]
    ctrl = bl["control_and_sensors"]
    ew_opt = ctrl["ew_optical_link"]
    bv = ba["bearing_variants"][bearing_variant]

    optical_mode = regime in ("Regime_2", "Regime_3A", "Regime_3B")

    if regime == "Regime_3A":
        gd_nom = float(road["regime3_tiers"]["Tier_3A_Class_B"]["Gd_n0_m3"])
        gd_lo, gd_hi = gd_nom * 0.90, gd_nom * 1.10
    elif regime == "Regime_3B":
        gd_nom = float(road["regime3_tiers"]["Tier_3B_Class_C"]["Gd_n0_m3"])
        gd_lo, gd_hi = gd_nom * 0.90, gd_nom * 1.10
    else:
        gd_nom = float(road["Gd_n0_nominal_m3"])
        gd_lo, gd_hi = float(road["Gd_n0_fresh_iri_range_m3"][0]), float(road["Gd_n0_fresh_iri_range_m3"][1])

    if randomize_mc:
        gd_n0 = rng.uniform(gd_lo, gd_hi, size=batch_size)
        m_parcel = np.full(batch_size, float(bl["parcel"]["mass_nominal_kg"]), dtype=np.float64)
        wind_spd = np.full(batch_size, float(wind_speed_m_s), dtype=np.float64)
        wind_yaw = np.full(batch_size, float(wind_yaw_deg), dtype=np.float64)
        if optical_mode:
            v2v_lag = np.clip(
                rng.normal(float(ew_opt["differential_total_lag_s"]), float(ew_opt["differential_lag_jitter_s"]), size=batch_size),
                0.011,
                0.020,
            )
            # RTK-GNSS disabled; 2 mm RMS passive monocular fiducial tracker on bell-mouth nose cone
            rtk_lat = np.full(batch_size, float(ew_opt["passive_fiducial_rms_m"]), dtype=np.float64)
            rtk_lon = np.full(batch_size, float(ew_opt["passive_fiducial_rms_m"]), dtype=np.float64)
        else:
            v2v_lag = np.clip(
                rng.normal(float(ba["abort_protocol"]["combined_v2v_brake_lag_nominal_s"]), float(ctrl["v2v_jitter_std_s"]), size=batch_size),
                0.035,
                0.070,
            )
            rtk_lat = rng.uniform(ctrl["rtk_lat_rms_range_m"][0], ctrl["rtk_lat_rms_range_m"][1], size=batch_size)
            rtk_lon = rng.uniform(ctrl["rtk_lon_rms_range_m"][0], ctrl["rtk_lon_rms_range_m"][1], size=batch_size)
        mu_b = rng.uniform(bv["mu_range"][0], bv["mu_range"][1], size=batch_size)
        p_launch = rng.normal(float(ba["pneumatic_sabot"]["launch_pressure_nominal_pa"]), 600.0, size=batch_size)
        gap0 = np.full(batch_size, float(ba["boom_geometry"]["nominal_bumper_gap_m"]), dtype=np.float64)
    else:
        gd_n0 = np.full(batch_size, gd_nom, dtype=np.float64)
        m_parcel = np.full(batch_size, float(bl["parcel"]["mass_nominal_kg"]), dtype=np.float64)
        wind_spd = np.full(batch_size, float(wind_speed_m_s), dtype=np.float64)
        wind_yaw = np.full(batch_size, float(wind_yaw_deg), dtype=np.float64)
        if optical_mode:
            v2v_lag = np.full(batch_size, float(ew_opt["differential_total_lag_s"]), dtype=np.float64)
            rtk_lat = np.full(batch_size, float(ew_opt["passive_fiducial_rms_m"]), dtype=np.float64)
            rtk_lon = np.full(batch_size, float(ew_opt["passive_fiducial_rms_m"]), dtype=np.float64)
        else:
            v2v_lag = np.full(batch_size, float(ba["abort_protocol"]["combined_v2v_brake_lag_nominal_s"]), dtype=np.float64)
            rtk_lat = np.full(batch_size, float(ctrl["rtk_lat_rms_nominal_m"]), dtype=np.float64)
            rtk_lon = np.full(batch_size, float(ctrl["rtk_lon_rms_nominal_m"]), dtype=np.float64)
        mu_b = np.full(batch_size, float(bv["mu_nominal"]), dtype=np.float64)
        p_launch = np.full(batch_size, float(ba["pneumatic_sabot"]["launch_pressure_nominal_pa"]), dtype=np.float64)
        gap0 = np.full(batch_size, float(ba["boom_geometry"]["nominal_bumper_gap_m"]), dtype=np.float64)

    return BatchScenarioInputs(
        gd_n0_m3=gd_n0,
        m_parcel_kg=m_parcel,
        wind_speed_m_s=wind_spd,
        wind_yaw_deg=wind_yaw,
        v2v_brake_lag_s=v2v_lag,
        rtk_lat_rms_m=rtk_lat,
        rtk_lon_rms_m=rtk_lon,
        mu_bearing=mu_b,
        p_launch_pa=p_launch,
        bumper_gap_m=gap0,
    )


class ContinuousSensorNoise:
    """Band-limited continuous-time trigonometric noise process for dt-invariant RK4 convergence."""

    def __init__(
        self,
        batch_size: int,
        n_harmonics: int,
        f_min_hz: float,
        f_max_hz: float,
        seed: int,
        device: torch.device,
        dtype: torch.dtype,
        shared_phases: bool = False,
    ) -> None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        freqs = torch.linspace(f_min_hz, f_max_hz, n_harmonics, device=device, dtype=torch.float64)
        self.omega = (2.0 * math.pi * freqs).unsqueeze(0).to(dtype)  # [1, M]
        # Draw random phases in FP64 first so FP32 and FP64 parity runs receive identical realizations
        shape_ph = (1, n_harmonics) if shared_phases else (batch_size, n_harmonics)
        phases_64 = torch.rand(shape_ph, generator=gen, device=device, dtype=torch.float64) * (2.0 * math.pi)
        if shared_phases:
            phases_64 = phases_64.expand(batch_size, n_harmonics).contiguous()
        self.phases = phases_64.to(dtype)
        self.norm = math.sqrt(2.0 / n_harmonics)

    def eval(self, t: float | torch.Tensor) -> torch.Tensor:
        """Return unit-RMS continuous noise sample [B] at time t (float or 0-D tensor)."""
        return self.norm * torch.sum(torch.sin(self.omega * t + self.phases), dim=1)


@torch.no_grad()
def run_batch_simulation(
    speed_m_s: float,
    chassis_key: str,
    bearing_variant: str,
    abort_case: str | None,
    configs: Dict[str, Any],
    batch_inputs: BatchScenarioInputs,
    road_curve_radius_m: Optional[float] = None,
    dt_s: Optional[float] = None,
    horizon_s: Optional[float] = None,
    seed: int = 20260101,
    device: torch.device | str = "cuda",
    precision_mode: str = "moving_fp32",
    x0_lead_global_m: float = 4200.0,
    record_traces: bool = False,
    trace_seed_idx: int = 0,
    regime: str = "Regime_1",
    precomputed_road_packed: Optional[torch.Tensor] = None,
    shared_phases: bool = False,
) -> Dict[str, Any]:
    """Execute one vectorized CUDA RK4 batch of N=B parallel Method 13 highway transfer simulations."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    state_dtype = torch.float64 if precision_mode == "global_fp64" else torch.float32

    bl = configs["baseline"]
    aw = configs["aero_wake"]
    ba = configs["boom_abort"]
    ctrl_cfg = bl["control_and_sensors"]
    acc_cfg = bl["acceptance_criteria"]
    road_cfg = bl["road_iso8608_class_a"]

    dt = float(dt_s if dt_s is not None else bl["solver"]["dt_s"])
    horizon = float(horizon_s if horizon_s is not None else bl["solver"]["horizon_s"])
    n_steps = int(round(horizon / dt))
    bsz = int(batch_inputs.m_parcel_kg.shape[0])

    # Regime-specific friction, braking scaling, and optical link configuration
    optical_mode = regime in ("Regime_2", "Regime_3A", "Regime_3B")
    mu_override: Optional[float] = None
    max_brake_override: Optional[float] = None
    lead_dec_ov: Optional[float] = None
    foll_dec_ov: Optional[float] = None
    foll_lag_ov: Optional[float] = None

    if regime in ("Regime_3A", "Regime_3B"):
        tier_key = "Tier_3A_Class_B" if regime == "Regime_3A" else "Tier_3B_Class_C"
        tc = road_cfg["regime3_tiers"][tier_key]
        mu_override = float(tc["mu_road"])
        max_brake_override = float(tc["follower_brake_decel_m_per_s2"])
        if abort_case == "Abort_Case_1":
            lead_dec_ov = float(tc["follower_brake_decel_m_per_s2"])
            foll_dec_ov = float(tc["follower_brake_decel_m_per_s2"])
        elif abort_case == "Abort_Case_2":
            lead_dec_ov = float(tc["lead_asymmetric_cap_m_per_s2"])
            foll_dec_ov = float(tc["follower_brake_decel_m_per_s2"])
        elif abort_case == "Abort_Case_3":
            lead_dec_ov = float(tc["lead_fault_decel_m_per_s2"])
            foll_dec_ov = float(tc["follower_brake_decel_m_per_s2"])
    if optical_mode:
        foll_lag_ov = float(ctrl_cfg["ew_optical_link"]["differential_total_lag_s"])

    vp: VehicleParams = build_vehicle_params(
        bl, aw, chassis_key, mu_road_override=mu_override, max_brake_override=max_brake_override
    )
    bp: BoomSabotParams = build_boom_sabot_params(aw, ba, bearing_variant)
    ap: AbortParams = build_abort_params(
        ba, abort_case, lead_decel_override=lead_dec_ov, follower_decel_override=foll_dec_ov, follower_lag_override=foll_lag_ov
    )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    dx_road = float(road_cfg["spatial_dx_m"])
    if precomputed_road_packed is not None:
        road_packed = precomputed_road_packed
    else:
        road = generate_iso8608_dual_track_batch(
            batch_size=bsz,
            gd_n0_batch=batch_inputs.gd_n0_m3,
            length_m=float(road_cfg["highway_length_m"]),
            dx_m=dx_road,
            waviness_w=float(road_cfg["waviness_w"]),
            wavelength_min_m=float(road_cfg["wavelength_min_m"]),
            wavelength_max_m=float(road_cfg["wavelength_max_m"]),
            track_width_m=vp.track,
            coherence_rho=float(road_cfg["track_coherence_rho"]),
            contact_patch_length_m=float(road_cfg["contact_patch_length_m"]),
            seed=seed,
            device=dev,
            dtype=state_dtype,
            shared_phases=shared_phases,
        )
        road_packed = torch.stack(
            [road["z_left"], road["z_right"], road["dzdx_left"], road["dzdx_right"]], dim=-1
        ).contiguous()
        del road
    n_road_pts = road_packed.shape[1]
    road_len_m = float(n_road_pts) * dx_road

    # Convert per-seed batch inputs to device tensors
    m_parcel = torch.as_tensor(batch_inputs.m_parcel_kg, device=dev, dtype=state_dtype)
    wind_spd = torch.as_tensor(batch_inputs.wind_speed_m_s, device=dev, dtype=state_dtype)
    wind_yaw_rad = torch.as_tensor(batch_inputs.wind_yaw_deg, device=dev, dtype=state_dtype) * (math.pi / 180.0)
    wind_vx = wind_spd * torch.cos(wind_yaw_rad)
    wind_vy = wind_spd * torch.sin(wind_yaw_rad)
    v2v_lag_s = torch.as_tensor(batch_inputs.v2v_brake_lag_s, device=dev, dtype=state_dtype)
    rtk_lat_rms = torch.as_tensor(batch_inputs.rtk_lat_rms_m, device=dev, dtype=state_dtype)
    rtk_lon_rms = torch.as_tensor(batch_inputs.rtk_lon_rms_m, device=dev, dtype=state_dtype)
    mu_bearing = torch.as_tensor(batch_inputs.mu_bearing, device=dev, dtype=state_dtype)
    p_launch = torch.as_tensor(batch_inputs.p_launch_pa, device=dev, dtype=state_dtype)
    gap_target = torch.as_tensor(batch_inputs.bumper_gap_m, device=dev, dtype=state_dtype)

    road_curv_val = 0.0 if (road_curve_radius_m is None or road_curve_radius_m <= 0.0) else (1.0 / float(road_curve_radius_m))
    road_curv = torch.full((bsz,), road_curv_val, device=dev, dtype=state_dtype)

    # Continuous-time Kalman-fused RTK-GNSS/LiDAR drift noise (realistic 0.05-0.25 Hz drift bandwidth)
    noise_lat_l = ContinuousSensorNoise(bsz, 6, 0.05, 0.25, seed + 101, dev, state_dtype, shared_phases=shared_phases)
    noise_lat_f = ContinuousSensorNoise(bsz, 6, 0.05, 0.25, seed + 202, dev, state_dtype, shared_phases=shared_phases)
    noise_lon_f = ContinuousSensorNoise(bsz, 6, 0.05, 0.30, seed + 303, dev, state_dtype, shared_phases=shared_phases)
    noise_opt = ContinuousSensorNoise(bsz, 6, 0.50, 4.00, seed + 404, dev, state_dtype, shared_phases=shared_phases)

    gen_ph = torch.Generator(device=dev)
    gen_ph.manual_seed(seed + 505)
    ph_shape = (1,) if shared_phases else (bsz,)
    shedding_phase = (
        torch.rand(ph_shape, generator=gen_ph, device=dev, dtype=torch.float64) * (2.0 * math.pi)
    ).to(state_dtype)
    if shared_phases:
        shedding_phase = shedding_phase.expand(bsz).contiguous()

    # Initial states: steady cruise at speed_m_s.
    # In moving_fp32 mode, state[:, 0] stores dv = v_lon - speed_m_s (moving-frame velocity perturbation,
    # keeping ULP ~ 1e-10 m/s in FP32 instead of 7.6e-6 m/s at 75 m/s!). In global_fp64, v_frame_ref = 0.0.
    v_frame_ref = 0.0 if precision_mode == "global_fp64" else float(speed_m_s)
    lead_state = torch.zeros((bsz, VEH_STATE_DIM), device=dev, dtype=state_dtype)
    foll_state = torch.zeros((bsz, VEH_STATE_DIM), device=dev, dtype=state_dtype)
    lead_state[:, 0] = speed_m_s - v_frame_ref
    foll_state[:, 0] = speed_m_s - v_frame_ref
    if road_curv_val != 0.0:
        r_eq = speed_m_s * road_curv_val
        delta_eq = vp.L * road_curv_val + 0.0022 * (speed_m_s * speed_m_s * road_curv_val)
        lead_state[:, 4] = r_eq
        foll_state[:, 4] = r_eq
        lead_state[:, 24] = delta_eq
        foll_state[:, 24] = delta_eq

    # Moving-reference-frame coordinate state:
    #   x_lead_global: ALWAYS FP64 [B]
    #   bumper_gap:    state_dtype [B] (FP32 in moving_fp32)
    #   x_foll_global: FP64 [B] (used directly only in global_fp64 mode)
    x_lead_global = torch.full((bsz,), float(x0_lead_global_m), device=dev, dtype=torch.float64)
    bumper_gap = gap_target.clone()
    x_foll_global = x_lead_global - (vp.length + bumper_gap.to(torch.float64))

    # Sabot states [B]
    s_pos = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    s_vel = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    tube_accel_len = torch.clamp(0.5 * gap_target, min=0.75, max=1.50)

    # Abort state latches
    abort_triggered = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    t_abort_trigger = torch.full((bsz,), 1e9, device=dev, dtype=state_dtype)
    sabot_frac_at_abort = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    uncontained_ejection = torch.zeros((bsz,), device=dev, dtype=torch.bool)

    # V2V / Optical feedforward delay ring buffer
    if optical_mode:
        comm_delay_s = torch.full((bsz,), float(ctrl_cfg["ew_optical_link"]["optical_link_latency_s"]), device=dev, dtype=state_dtype)
    else:
        comm_delay_s = torch.clamp(v2v_lag_s * 0.40, min=0.010, max=0.045)
    v2v_comm_steps = torch.clamp(torch.round(comm_delay_s / dt).to(torch.long), min=1)
    max_v2v_steps = int(torch.max(v2v_comm_steps).item()) + 2
    v2v_buf = V2VDelayBuffer(bsz, max_v2v_steps, 0.0, speed_m_s - v_frame_ref, dev, state_dtype)

    # Fused [2*B] online 1000 Hz ISO 2631-1 filters (W_k vertical, W_d horizontal) -> 2x fewer FP64 SOS loops!
    fs_hz = 1.0 / dt
    flt_wk_2b = BatchedISO2631Filter("wk", fs_hz, 2 * bsz, dev, state_dtype)
    flt_wd_2b = BatchedISO2631Filter("wd", fs_hz, 2 * bsz, dev, state_dtype)

    # On-the-fly scalar telemetry accumulators (exclude initial 0.4 s settling transient for RMS)
    settle_steps = int(round(0.40 / dt))
    rms_count = 0
    sum_aw_l_sq = torch.zeros((bsz,), device=dev, dtype=torch.float64)
    sum_aw_f_sq = torch.zeros((bsz,), device=dev, dtype=torch.float64)

    # Tire DLC accumulators per wheel (mean & variance of Fz during steady/pre-abort cruise)
    dlc_count = 0
    fz_l_sum = torch.zeros((bsz, 4), device=dev, dtype=torch.float64)
    fz_l_sq = torch.zeros((bsz, 4), device=dev, dtype=torch.float64)
    fz_f_sum = torch.zeros((bsz, 4), device=dev, dtype=torch.float64)
    fz_f_sq = torch.zeros((bsz, 4), device=dev, dtype=torch.float64)

    # Peak trackers [B]
    min_bumper_gap = bumper_gap.clone()
    max_stroke_dev = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_chassis_g = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_jerk = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_slip_deg = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_lane_exc = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_yaw_pert_deg_s = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_sabot_g = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_sabot_v = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_binding_N = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_midspan_Nm = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_roller_N = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_collar_lat_N = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_collar_vert_N = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_wake_shift_m = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_recoil_N = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    max_lead_heave = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    max_lead_pitch_deg = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    max_lead_roll_deg = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    max_rel_lat_m = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    peak_gimbal_deg = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    f_shed_last = torch.zeros((bsz,), device=dev, dtype=state_dtype)

    prev_a_l = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    prev_a_f = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    prev_a_lead_val = torch.zeros((bsz,), device=dev, dtype=state_dtype)

    # Optional 100 Hz trace buffer (only for one representative seed idx when record_traces=True)
    trace_stride = max(1, int(round(0.01 / dt)))
    traces: Optional[Dict[str, list]] = None
    if record_traces:
        traces = {
            "t_s": [],
            "bumper_gap_m": [],
            "binding_force_N": [],
            "sabot_accel_g": [],
            "sabot_pos_m": [],
            "recoil_force_N": [],
            "cabin_aw_foll_m_s2": [],
            "tire_dlc_inst_front": [],
            "slip_angle_max_deg": [],
            "lane_excursion_m": [],
        }

    r_curve_eq_deg_s = abs(speed_m_s * road_curv_val) * (180.0 / math.pi)
    fz_f0, _ = static_corner_loads(vp)
    veh_cache = build_vehicle_device_cache(vp, dev, state_dtype)
    batch_idx = torch.arange(bsz, device=dev)
    lead_tau_ab_t = torch.full((bsz,), ap.lead_ramp_tau_s, device=dev, dtype=state_dtype)
    tau_act_t = torch.full((bsz,), vp.tau_act, device=dev, dtype=state_dtype)
    foll_tau_ab_t = torch.full((bsz,), 0.025, device=dev, dtype=state_dtype)
    ones_b = torch.ones((bsz,), device=dev, dtype=state_dtype)
    rms_count_b = torch.zeros((bsz,), device=dev, dtype=torch.float64)
    dlc_count_b = torch.zeros((bsz,), device=dev, dtype=torch.float64)
    # Single scalar simulation clock in FP64 eliminates 5,000-step FP32 dt accumulation drift
    t_gpu = torch.zeros((), device=dev, dtype=torch.float64)
    settle_t = float(settle_steps) * dt
    a_curve = speed_m_s * speed_m_s * road_curv_val

    # Latest step scalars for optional 100 Hz trace sampling outside the CUDA graph
    last_binding_N = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    last_sabot_g = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    last_recoil_N = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    last_aw_f_inst = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    last_fz_f0 = torch.full((bsz,), fz_f0, device=dev, dtype=state_dtype)
    last_slip_max = torch.zeros((bsz,), device=dev, dtype=state_dtype)
    last_lane_err = torch.zeros((bsz,), device=dev, dtype=state_dtype)

    # Vectorized 4-axle road gather for BOTH vehicles in a single batched indexing op (4x fewer GPU kernels)
    batch_idx_4 = batch_idx.unsqueeze(1).expand(bsz, 4)
    wind_vx_2b = torch.cat([wind_vx, wind_vx], dim=0)
    wind_vy_2b = torch.cat([wind_vy, wind_vy], dim=0)
    road_curv_2b = torch.cat([road_curv, road_curv], dim=0)
    zeros_b = torch.zeros((bsz,), device=dev, dtype=state_dtype)

    def _sample_both_vehicles_road(
        x_l_cg64: torch.Tensor, x_f_cg64: torch.Tensor, v_l: torch.Tensor, v_f: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [B, 4] axle x positions: [lead_front, lead_rear, foll_front, foll_rear]
        x_ax = torch.stack([x_l_cg64 + vp.a, x_l_cg64 - vp.b, x_f_cg64 + vp.a, x_f_cg64 - vp.b], dim=1)
        idx_f = torch.remainder(x_ax, road_len_m) / dx_road
        idx0 = torch.floor(idx_f).to(torch.long) % n_road_pts
        idx1 = (idx0 + 1) % n_road_pts
        frac = (idx_f - torch.floor(idx_f)).to(state_dtype).unsqueeze(-1)
        # Single fused gather: [B, 4, 4] -> last dim is [z_left, z_right, dzdx_left, dzdx_right]
        vals = road_packed[batch_idx_4, idx0] + frac * (road_packed[batch_idx_4, idx1] - road_packed[batch_idx_4, idx0])

        # Assemble [2*B, 4] wheel road heights [FL, FR, RL, RR] and vertical velocities
        z_l = torch.stack([vals[:, 0, 0], vals[:, 0, 1], vals[:, 1, 0], vals[:, 1, 1]], dim=1)
        z_f = torch.stack([vals[:, 2, 0], vals[:, 2, 1], vals[:, 3, 0], vals[:, 3, 1]], dim=1)
        dz_l = torch.stack([vals[:, 0, 2], vals[:, 0, 3], vals[:, 1, 2], vals[:, 1, 3]], dim=1) * v_l.unsqueeze(1)
        dz_f = torch.stack([vals[:, 2, 2], vals[:, 2, 3], vals[:, 3, 2], vals[:, 3, 3]], dim=1) * v_f.unsqueeze(1)
        return torch.cat([z_l, z_f], dim=0), torch.cat([dz_l, dz_f], dim=0)

    # Helper evaluating full coupled ODE right-hand side at a given RK4 stage
    def _coupled_rhs(
        t_stage: torch.Tensor,
        l_st: torch.Tensor,
        f_st: torch.Tensor,
        x_l_64: torch.Tensor,
        gap_st: torch.Tensor,
        x_f_64: torch.Tensor,
        s_p: torch.Tensor,
        s_v: torch.Tensor,
        a_lead_del: torch.Tensor,
        v_lead_del: torch.Tensor,
        trig_flag: torch.Tensor,
        t_trig: torch.Tensor,
        s_frac_trig: torch.Tensor,
    ):
        if precision_mode == "global_fp64":
            gap_eff = (x_l_64 - x_f_64 - vp.length).to(state_dtype)
            x_f_lookup = x_f_64
        else:
            gap_eff = gap_st
            x_f_lookup = x_l_64 - (vp.length + gap_st.to(torch.float64))

        # Both l_st[:, 0] and f_st[:, 0] are relative to v_frame_ref, so their difference is exact!
        gap_vel = l_st[:, 0] - f_st[:, 0]
        v_l_abs = l_st[:, 0] + v_frame_ref
        v_f_abs = f_st[:, 0] + v_frame_ref

        lead_a_ab, foll_a_ab, collar_docked, gate_act, gate_dec = evaluate_abort_commands(
            t_stage, t_trig, trig_flag, s_frac_trig, v2v_lag_s, ap
        )

        opt_noise = float(ctrl_cfg["optical_tip_rms_nominal_m"]) * noise_opt.eval(t_stage)
        y_l_meas = l_st[:, 2] + rtk_lat_rms * noise_lat_l.eval(t_stage)
        y_f_meas = f_st[:, 2] + rtk_lat_rms * noise_lat_f.eval(t_stage)
        gap_meas = gap_eff + rtk_lon_rms * noise_lon_f.eval(t_stage) + opt_noise

        rel_y = (l_st[:, 2] - vp.b * l_st[:, 3]) - (f_st[:, 2] + vp.a * f_st[:, 3])
        rel_vy = (l_st[:, 1] - vp.b * l_st[:, 4]) - (f_st[:, 1] + vp.a * f_st[:, 4])
        rel_z = (l_st[:, 5] + vp.b * l_st[:, 9]) - (f_st[:, 5] - vp.a * f_st[:, 9])
        rel_vz = (l_st[:, 6] + vp.b * l_st[:, 10]) - (f_st[:, 6] - vp.a * f_st[:, 10])

        boom = compute_boom_aero_and_binding(
            t=t_stage,
            v_lon=0.5 * (v_l_abs + v_f_abs),
            wind_vx=wind_vx,
            wind_vy=wind_vy,
            bumper_gap=gap_eff,
            gap_vel=gap_vel,
            rel_y=rel_y,
            rel_vy=rel_vy,
            rel_z=rel_z,
            rel_vz=rel_vz,
            mu_bearing=mu_bearing,
            docked_mask=collar_docked,
            shedding_phase=shedding_phase,
            bp=bp,
        )

        s_v_dot, f_lead_rec, f_foll_rec, _ = compute_polytropic_sabot_rhs(
            s_pos=s_p,
            s_vel=s_v,
            t=t_stage,
            m_parcel=m_parcel,
            p_launch=p_launch,
            tube_length=tube_accel_len,
            gate_arrest_active=gate_act,
            gate_target_decel=gate_dec,
            bp=bp,
            enable_bleed=True,
        )

        lead_dr, foll_dr = compute_platoon_drag_reduction(gap_eff, boom["beta_rad"], bp)

        lead_a_cruise = 0.85 * ((speed_m_s - v_frame_ref) - l_st[:, 0])
        lead_a_cmd = torch.where(trig_flag > 0.5, lead_a_ab, lead_a_cruise)

        v_rel_meas = v_lead_del - f_st[:, 0]
        foll_a_cacc = compute_cacc_longitudinal_cmd(gap_meas, gap_target, v_rel_meas, a_lead_del, ctrl_cfg)
        dt_ab = torch.clamp(t_stage - t_trig, min=0.0)
        foll_in_deadtime = (trig_flag > 0.5) & (dt_ab < v2v_lag_s)
        foll_ab_active = (trig_flag > 0.5) & (dt_ab >= v2v_lag_s)
        foll_a_cmd = torch.where(foll_ab_active, foll_a_ab, torch.where(foll_in_deadtime, zeros_b, foll_a_cacc))

        lead_tau = torch.where(trig_flag > 0.5, lead_tau_ab_t, tau_act_t)
        foll_tau = torch.where(foll_ab_active, foll_tau_ab_t, tau_act_t)

        lead_delta_cmd = compute_lateral_mpc_steer(
            y_l_meas, l_st[:, 1], l_st[:, 3], l_st[:, 4], v_l_abs, road_curv,
            boom["f_gimbal_lat_N"], vp.L, vp.m_curb, ctrl_cfg
        )
        foll_delta_cmd = compute_lateral_mpc_steer(
            y_f_meas, f_st[:, 1], f_st[:, 3], f_st[:, 4], v_f_abs, road_curv,
            boom["f_collar_lat_N"], vp.L, vp.m_curb, ctrl_cfg
        )

        f_lead_ext = torch.stack(
            [
                f_lead_rec - boom["f_bind_axial_N"],
                boom["f_gimbal_lat_N"],
                -boom["f_collar_vert_N"],
            ],
            dim=1,
        )
        f_foll_ext = torch.stack(
            [
                f_foll_rec + boom["f_bind_axial_N"],
                boom["f_collar_lat_N"],
                boom["f_collar_vert_N"],
            ],
            dim=1,
        )
        dz_attach = bp.attach_z_m - vp.h_cg
        m_lead_ext = torch.stack(
            [
                -dz_attach * boom["f_gimbal_lat_N"],
                dz_attach * (f_lead_rec - boom["f_bind_axial_N"]) + vp.b * boom["f_collar_vert_N"],
                -vp.b * boom["f_gimbal_lat_N"],
            ],
            dim=1,
        )
        m_foll_ext = torch.stack(
            [
                -dz_attach * boom["f_collar_lat_N"],
                dz_attach * (f_foll_rec + boom["f_bind_axial_N"]) - vp.a * boom["f_collar_vert_N"],
                vp.a * boom["f_collar_lat_N"],
            ],
            dim=1,
        )

        z_2b, dz_2b = _sample_both_vehicles_road(x_l_64, x_f_lookup, v_l_abs, v_f_abs)
        st_2b = torch.cat([l_st, f_st], dim=0)
        a_cmd_2b = torch.cat([lead_a_cmd, foll_a_cmd], dim=0)
        d_cmd_2b = torch.cat([lead_delta_cmd, foll_delta_cmd], dim=0)
        dr_2b = torch.cat([lead_dr, foll_dr], dim=0)
        f_ext_2b = torch.cat([f_lead_ext, f_foll_ext], dim=0)
        m_ext_2b = torch.cat([m_lead_ext, m_foll_ext], dim=0)
        tau_2b = torch.cat([lead_tau, foll_tau], dim=0)

        d_2b, tel_2b = vehicle_14dof_rhs(
            st_2b, a_cmd_2b, d_cmd_2b, z_2b, dz_2b, wind_vx_2b, wind_vy_2b,
            dr_2b, f_ext_2b, m_ext_2b, road_curv_2b, vp, actuator_override_tau=tau_2b,
            cache=veh_cache, v_frame_ref=v_frame_ref
        )
        dl, df = d_2b[:bsz], d_2b[bsz:]
        tel_l = {k: v[:bsz] for k, v in tel_2b.items()}
        tel_f = {k: v[bsz:] for k, v in tel_2b.items()}

        dx_l_64 = l_st[:, 0].to(torch.float64) + v_frame_ref
        dx_f_64 = f_st[:, 0].to(torch.float64) + v_frame_ref
        dgap = gap_vel

        return dl, df, dx_l_64, dgap, dx_f_64, s_v, s_v_dot, tel_l, tel_f, boom, f_lead_rec

    half_dt = 0.5 * dt
    c6 = dt / 6.0

    def _one_rk4_step() -> None:
        """Advance all coupled states & online telemetry by one RK4 step (100% in-place, CUDA-Graph safe)."""
        t_now = t_gpu

        if ap.active:
            sabot_frac = s_pos / torch.clamp(tube_accel_len * 2.0, min=1.0)
            newly_trig = (abort_triggered < 0.5) & (sabot_frac >= ap.trigger_sabot_frac)
            abort_triggered.copy_(torch.where(newly_trig, ones_b, abort_triggered))
            t_abort_trigger.copy_(torch.where(newly_trig, ones_b * t_now.to(state_dtype), t_abort_trigger))
            sabot_frac_at_abort.copy_(torch.where(newly_trig, sabot_frac, sabot_frac_at_abort))

        a_lead_del, v_lead_del = v2v_buf.push_and_read(prev_a_lead_val, lead_state[:, 0], v2v_comm_steps)

        t_s1 = t_now.to(state_dtype)
        t_s2 = (t_now + half_dt).to(state_dtype)
        t_s4 = (t_now + dt).to(state_dtype)
        k1_l, k1_f, k1_xl, k1_g, k1_xf, k1_sp, k1_sv, tel_l, tel_f, boom, f_rec = _coupled_rhs(
            t_s1, lead_state, foll_state, x_lead_global, bumper_gap, x_foll_global,
            s_pos, s_vel, a_lead_del, v_lead_del, abort_triggered, t_abort_trigger, sabot_frac_at_abort
        )
        k2_l, k2_f, k2_xl, k2_g, k2_xf, k2_sp, k2_sv, _, _, _, _ = _coupled_rhs(
            t_s2,
            lead_state + half_dt * k1_l,
            foll_state + half_dt * k1_f,
            x_lead_global + half_dt * k1_xl,
            bumper_gap + half_dt * k1_g,
            x_foll_global + half_dt * k1_xf,
            s_pos + half_dt * k1_sp,
            s_vel + half_dt * k1_sv,
            a_lead_del, v_lead_del, abort_triggered, t_abort_trigger, sabot_frac_at_abort,
        )
        k3_l, k3_f, k3_xl, k3_g, k3_xf, k3_sp, k3_sv, _, _, _, _ = _coupled_rhs(
            t_s2,
            lead_state + half_dt * k2_l,
            foll_state + half_dt * k2_f,
            x_lead_global + half_dt * k2_xl,
            bumper_gap + half_dt * k2_g,
            x_foll_global + half_dt * k2_xf,
            s_pos + half_dt * k2_sp,
            s_vel + half_dt * k2_sv,
            a_lead_del, v_lead_del, abort_triggered, t_abort_trigger, sabot_frac_at_abort,
        )
        k4_l, k4_f, k4_xl, k4_g, k4_xf, k4_sp, k4_sv, _, _, _, _ = _coupled_rhs(
            t_s4,
            lead_state + dt * k3_l,
            foll_state + dt * k3_f,
            x_lead_global + dt * k3_xl,
            bumper_gap + dt * k3_g,
            x_foll_global + dt * k3_xf,
            s_pos + dt * k3_sp,
            s_vel + dt * k3_sv,
            a_lead_del, v_lead_del, abort_triggered, t_abort_trigger, sabot_frac_at_abort,
        )

        lead_state.add_(c6 * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l))
        foll_state.add_(c6 * (k1_f + 2.0 * k2_f + 2.0 * k3_f + k4_f))
        x_lead_global.add_(c6 * (k1_xl + 2.0 * k2_xl + 2.0 * k3_xl + k4_xl))
        if precision_mode == "global_fp64":
            x_foll_global.add_(c6 * (k1_xf + 2.0 * k2_xf + 2.0 * k3_xf + k4_xf))
            bumper_gap.copy_((x_lead_global - x_foll_global - vp.length).to(state_dtype))
        else:
            bumper_gap.add_(c6 * (k1_g + 2.0 * k2_g + 2.0 * k3_g + k4_g))
        s_pos.copy_(torch.clamp(s_pos + c6 * (k1_sp + 2.0 * k2_sp + 2.0 * k3_sp + k4_sp), min=0.0))
        s_vel.add_(c6 * (k1_sv + 2.0 * k2_sv + 2.0 * k3_sv + k4_sv))

        prev_a_lead_val.copy_(tel_l["a_lon"])

        aw_z_2b = flt_wk_2b.step(torch.cat([tel_l["a_vert"], tel_f["a_vert"]], dim=0))
        aw_y_2b = flt_wd_2b.step(torch.cat([tel_l["a_lat"], tel_f["a_lat"]], dim=0))
        aw_zl, aw_zf = aw_z_2b[:bsz], aw_z_2b[bsz:]
        aw_yl, aw_yf = aw_y_2b[:bsz], aw_y_2b[bsz:]

        past_settle = (t_now >= settle_t)
        pre_ab_mask = ((abort_triggered < 0.5) & past_settle).to(torch.float64)
        aw_l_sq = (aw_zl.to(torch.float64) ** 2) + ((1.4 * aw_yl.to(torch.float64)) ** 2)
        aw_f_sq = (aw_zf.to(torch.float64) ** 2) + ((1.4 * aw_yf.to(torch.float64)) ** 2)
        sum_aw_l_sq.add_(aw_l_sq * pre_ab_mask)
        sum_aw_f_sq.add_(aw_f_sq * pre_ab_mask)
        rms_count_b.add_(pre_ab_mask)

        fzl64 = tel_l["fz_wheels"].to(torch.float64)
        fzf64 = tel_f["fz_wheels"].to(torch.float64)
        m4 = pre_ab_mask.unsqueeze(1)
        fz_l_sum.add_(fzl64 * m4)
        fz_l_sq.add_((fzl64 * fzl64) * m4)
        fz_f_sum.add_(fzf64 * m4)
        fz_f_sq.add_((fzf64 * fzf64) * m4)
        dlc_count_b.add_(pre_ab_mask)

        bind_shock_g = (boom["f_bind_mag_N"] * bp.collar_shock_trans) / (vp.m_curb * G_ACCEL)
        a_l_mag = torch.sqrt(tel_l["a_lon"] ** 2 + tel_l["a_lat"] ** 2 + tel_l["a_vert"] ** 2)
        a_f_mag = torch.sqrt(tel_f["a_lon"] ** 2 + tel_f["a_lat"] ** 2 + tel_f["a_vert"] ** 2)
        a_l_trans_g = torch.clamp(a_l_mag - a_curve, min=0.0) / G_ACCEL
        a_f_trans_g = torch.clamp(a_f_mag - a_curve, min=0.0) / G_ACCEL + 0.35 * bind_shock_g

        pre_ab_f = ((abort_triggered < 0.5) & past_settle).to(state_dtype)
        peak_chassis_g.copy_(torch.maximum(peak_chassis_g, torch.maximum(a_l_trans_g, a_f_trans_g) * pre_ab_f))

        macro_jerk_l = torch.abs(k1_l[:, 23] + boom["f_bind_axial_N"] * bp.collar_shock_trans / (vp.m_curb * 0.08))
        macro_jerk_f = torch.abs(k1_f[:, 23] + boom["f_bind_axial_N"] * bp.collar_shock_trans / (vp.m_curb * 0.08))
        peak_jerk.copy_(torch.maximum(peak_jerk, torch.maximum(macro_jerk_l, macro_jerk_f) * pre_ab_f))

        min_bumper_gap.copy_(torch.minimum(min_bumper_gap, bumper_gap))
        max_stroke_dev.copy_(torch.maximum(max_stroke_dev, torch.abs(bumper_gap - gap_target)))

        past_settle_f = past_settle.to(state_dtype)
        slip_l = torch.max(torch.abs(tel_l["alpha_wheels"]), dim=1).values * (180.0 / math.pi)
        slip_f = torch.max(torch.abs(tel_f["alpha_wheels"]), dim=1).values * (180.0 / math.pi)
        slip_both = torch.maximum(slip_l, slip_f)
        peak_slip_deg.copy_(torch.maximum(peak_slip_deg, slip_both * past_settle_f))

        lane_err = torch.maximum(torch.abs(lead_state[:, 2]), torch.abs(foll_state[:, 2]))
        peak_lane_exc.copy_(torch.maximum(peak_lane_exc, lane_err * past_settle_f))

        yaw_pert_l = torch.abs(lead_state[:, 4] * (180.0 / math.pi) - r_curve_eq_deg_s)
        yaw_pert_f = torch.abs(foll_state[:, 4] * (180.0 / math.pi) - r_curve_eq_deg_s)
        peak_yaw_pert_deg_s.copy_(torch.maximum(peak_yaw_pert_deg_s, torch.maximum(yaw_pert_l, yaw_pert_f) * past_settle_f))

        sabot_g = torch.abs(k1_sv) / G_ACCEL
        peak_sabot_g.copy_(torch.maximum(peak_sabot_g, sabot_g))
        peak_sabot_v.copy_(torch.maximum(peak_sabot_v, torch.abs(s_vel)))

        peak_binding_N.copy_(torch.maximum(peak_binding_N, boom["f_bind_mag_N"]))
        peak_midspan_Nm.copy_(torch.maximum(peak_midspan_Nm, boom["m_midspan_Nm"]))
        peak_roller_N.copy_(torch.maximum(peak_roller_N, boom["n_couple_total_N"]))
        peak_collar_lat_N.copy_(torch.maximum(peak_collar_lat_N, torch.abs(boom["f_collar_lat_N"])))
        peak_collar_vert_N.copy_(torch.maximum(peak_collar_vert_N, torch.abs(boom["f_collar_vert_N"])))
        peak_wake_shift_m.copy_(torch.maximum(peak_wake_shift_m, boom["wake_shift_m"]))
        peak_recoil_N.copy_(torch.maximum(peak_recoil_N, torch.abs(f_rec)))
        f_shed_last.copy_(boom["f_shed_hz"])

        max_lead_heave.copy_(torch.maximum(max_lead_heave, torch.abs(lead_state[:, 5])))
        max_lead_pitch_deg.copy_(torch.maximum(max_lead_pitch_deg, torch.abs(lead_state[:, 9]) * (180.0 / math.pi)))
        max_lead_roll_deg.copy_(torch.maximum(max_lead_roll_deg, torch.abs(lead_state[:, 7]) * (180.0 / math.pi)))
        rel_lat_now = (lead_state[:, 2] - vp.b * lead_state[:, 3]) - (foll_state[:, 2] + vp.a * foll_state[:, 3])
        rel_vert_now = (lead_state[:, 5] + vp.b * lead_state[:, 9]) - (foll_state[:, 5] - vp.a * foll_state[:, 9])
        max_rel_lat_m.copy_(torch.maximum(max_rel_lat_m, torch.abs(lead_state[:, 2] - foll_state[:, 2])))
        gimbal_ang_deg = torch.atan2(
            torch.sqrt(rel_lat_now * rel_lat_now + rel_vert_now * rel_vert_now),
            torch.clamp(bumper_gap, min=0.5),
        ) * (180.0 / math.pi)
        peak_gimbal_deg.copy_(torch.maximum(peak_gimbal_deg, gimbal_ang_deg))

        if ap.active:
            dt_ab_now = torch.clamp(t_now - t_abort_trigger, min=0.0)
            uncontained_now = (abort_triggered > 0.5) & (dt_ab_now > 0.25) & (s_vel > 2.5) & (s_pos < tube_accel_len)
            uncontained_ejection.copy_(uncontained_ejection | uncontained_now)

        if record_traces:
            last_binding_N.copy_(boom["f_bind_mag_N"])
            last_sabot_g.copy_(sabot_g)
            last_recoil_N.copy_(f_rec)
            last_aw_f_inst.copy_(torch.sqrt(aw_zf * aw_zf + (1.4 * aw_yf) ** 2))
            last_fz_f0.copy_(tel_f["fz_wheels"][:, 0])
            last_slip_max.copy_(slip_both)
            last_lane_err.copy_(lane_err)

        t_gpu.add_(dt)

    # All mutable tensors mutated by _one_rk4_step (for clean pre-capture snapshot/restore)
    mutable_tensors = [
        lead_state, foll_state, x_lead_global, bumper_gap, x_foll_global, s_pos, s_vel,
        abort_triggered, t_abort_trigger, sabot_frac_at_abort, uncontained_ejection,
        v2v_buf.accel_buf, v2v_buf.vel_buf, v2v_buf.ptr,
        flt_wk_2b.z1, flt_wk_2b.z2, flt_wd_2b.z1, flt_wd_2b.z2,
        sum_aw_l_sq, sum_aw_f_sq, rms_count_b, fz_l_sum, fz_l_sq, fz_f_sum, fz_f_sq, dlc_count_b,
        min_bumper_gap, max_stroke_dev, peak_chassis_g, peak_jerk, peak_slip_deg, peak_lane_exc,
        peak_yaw_pert_deg_s, peak_sabot_g, peak_sabot_v, peak_binding_N, peak_midspan_Nm, peak_roller_N,
        peak_collar_lat_N, peak_collar_vert_N, peak_wake_shift_m, peak_recoil_N, f_shed_last,
        max_lead_heave, max_lead_pitch_deg, max_lead_roll_deg, max_rel_lat_m, peak_gimbal_deg,
        prev_a_lead_val, t_gpu,
        last_binding_N, last_sabot_g, last_recoil_N, last_aw_f_inst, last_fz_f0, last_slip_max, last_lane_err,
    ]

    # Execute integration: use CUDA Graph block replay on GPU (eliminates Windows WDDM kernel launch overhead!)
    block_steps = trace_stride if record_traces else min(50, max(1, n_steps))
    if dev.type == "cuda" and n_steps >= block_steps:
        init_snaps = [t_obj.clone() for t_obj in mutable_tensors]

        def _restore_init():
            for dst, src in zip(mutable_tensors, init_snaps):
                dst.copy_(src)

        # Warmup on default stream, then capture block_steps into a single CUDA Graph
        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cap):
            _one_rk4_step()
            _one_rk4_step()
        torch.cuda.current_stream(dev).wait_stream(s_cap)
        _restore_init()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s_cap):
            for _ in range(block_steps):
                _one_rk4_step()
        _restore_init()

        n_blocks = n_steps // block_steps
        rem_steps = n_steps % block_steps
        for b_i in range(n_blocks):
            g.replay()
            if traces is not None:
                i = trace_seed_idx
                t_val = float((b_i + 1) * block_steps * dt)
                traces["t_s"].append(round(t_val, 4))
                traces["bumper_gap_m"].append(float(bumper_gap[i].item()))
                traces["binding_force_N"].append(float(last_binding_N[i].item()))
                traces["sabot_accel_g"].append(float(last_sabot_g[i].item()))
                traces["sabot_pos_m"].append(float(s_pos[i].item()))
                traces["recoil_force_N"].append(float(last_recoil_N[i].item()))
                traces["cabin_aw_foll_m_s2"].append(float(last_aw_f_inst[i].item()))
                traces["tire_dlc_inst_front"].append(abs(float(last_fz_f0[i].item()) - fz_f0) / max(fz_f0, 1.0))
                traces["slip_angle_max_deg"].append(float(last_slip_max[i].item()))
                traces["lane_excursion_m"].append(float(last_lane_err[i].item()))
        for _ in range(rem_steps):
            _one_rk4_step()
        del g, init_snaps
    else:
        for step in range(n_steps):
            _one_rk4_step()
            if traces is not None and ((step + 1) % trace_stride == 0):
                i = trace_seed_idx
                traces["t_s"].append(round((step + 1) * dt, 4))
                traces["bumper_gap_m"].append(float(bumper_gap[i].item()))
                traces["binding_force_N"].append(float(last_binding_N[i].item()))
                traces["sabot_accel_g"].append(float(last_sabot_g[i].item()))
                traces["sabot_pos_m"].append(float(s_pos[i].item()))
                traces["recoil_force_N"].append(float(last_recoil_N[i].item()))
                traces["cabin_aw_foll_m_s2"].append(float(last_aw_f_inst[i].item()))
                traces["tire_dlc_inst_front"].append(abs(float(last_fz_f0[i].item()) - fz_f0) / max(fz_f0, 1.0))
                traces["slip_angle_max_deg"].append(float(last_slip_max[i].item()))
                traces["lane_excursion_m"].append(float(last_lane_err[i].item()))

    # Post-horizon exact full-stop closing check for emergency abort cases (when stopping time > 5 s)
    if ap.active:
        post_min_gap = analytical_post_horizon_min_gap(
            bumper_gap, lead_state[:, 0] + v_frame_ref, foll_state[:, 0] + v_frame_ref, ap.lead_decel, ap.follower_decel
        )
        min_bumper_gap = torch.minimum(min_bumper_gap, post_min_gap)

    # Finalize RMS cabin ISO 2631-1 acceleration & tire DLC
    denom_rms = torch.clamp(rms_count_b, min=1.0)
    cabin_rms_l = torch.sqrt(sum_aw_l_sq / denom_rms).to(torch.float32)
    cabin_rms_f = torch.sqrt(sum_aw_f_sq / denom_rms).to(torch.float32)
    cabin_rms_max = torch.maximum(cabin_rms_l, cabin_rms_f)

    denom_dlc = torch.clamp(dlc_count_b, min=1.0).unsqueeze(1)
    mean_fz_l = fz_l_sum / denom_dlc
    var_fz_l = torch.clamp((fz_l_sq / denom_dlc) - mean_fz_l * mean_fz_l, min=0.0)
    dlc_l = torch.sqrt(var_fz_l) / torch.clamp(mean_fz_l, min=100.0)

    mean_fz_f = fz_f_sum / denom_dlc
    var_fz_f = torch.clamp((fz_f_sq / denom_dlc) - mean_fz_f * mean_fz_f, min=0.0)
    dlc_f = torch.sqrt(var_fz_f) / torch.clamp(mean_fz_f, min=100.0)

    # Also compute front-axle aerodynamic lift unloading ratio (flags Config P front-lift instability)
    front_fz_mean_min = torch.minimum(
        torch.min(mean_fz_l[:, :2], dim=1).values,
        torch.min(mean_fz_f[:, :2], dim=1).values,
    ).to(torch.float32)
    front_lift_unload_frac = torch.clamp(1.0 - front_fz_mean_min / fz_f0, min=0.0)

    # Combined effective tire DLC (max across all 8 wheels)
    peak_tire_dlc = torch.maximum(
        torch.max(dlc_l, dim=1).values,
        torch.max(dlc_f, dim=1).values,
    ).to(torch.float32)

    # Evaluate hard acceptance criteria & first limiting failure mode per seed
    fail_collision = min_bumper_gap <= float(acc_cfg["min_bumper_gap_collision_m"])
    fail_ejection = uncontained_ejection
    fail_tire_speed = torch.full((bsz,), speed_m_s > vp.tire_vmax, device=dev, dtype=torch.bool)
    # Binding / collar shock failure: Variant 13A dry bushings generate > 180 N stick-slip drag -> collar shock/jerk
    fail_binding_shock = (peak_jerk > float(acc_cfg["peak_jerk_m_per_s3"])) | (
        peak_chassis_g > float(acc_cfg["peak_transient_chassis_g"])
    ) | ((max_stroke_dev > (0.5 * bp.telescoping_stroke_m)) & (not ap.active))
    fail_nvh_upper = cabin_rms_max > float(acc_cfg["iso2631_upper_rms_m_per_s2"])
    fail_nvh_comfort = cabin_rms_max > float(acc_cfg["iso2631_comfort_rms_m_per_s2"])
    fail_aero_lift = front_lift_unload_frac > 0.42  # >42% front axle aero unloading compromises steering authority
    fail_tire_dlc_slip = (peak_tire_dlc > float(acc_cfg["max_tire_dlc"])) | (
        peak_slip_deg > float(acc_cfg["max_tire_slip_angle_deg"])
    )
    fail_lane_yaw = (peak_lane_exc > float(acc_cfg["max_lane_excursion_m"])) | (
        peak_yaw_pert_deg_s > float(acc_cfg["max_yaw_rate_perturbation_deg_per_s"])
    )
    # Clean delivery check (for non-abort runs, sabot must reach receiver cushion)
    sabot_delivered = s_pos >= (tube_accel_len + 0.05)
    fail_sabot_delicate = (peak_sabot_g > float(acc_cfg["parcel_delicate_max_g"])) | (
        (~torch.tensor(ap.active, device=dev)) & (~sabot_delivered)
    )
    fail_sabot_rugged = (peak_sabot_g > float(acc_cfg["parcel_rugged_max_g"])) | (
        (~torch.tensor(ap.active, device=dev)) & (~sabot_delivered)
    )

    any_fail_delicate = (
        fail_collision
        | fail_ejection
        | fail_tire_speed
        | fail_binding_shock
        | fail_nvh_upper
        | fail_aero_lift
        | fail_tire_dlc_slip
        | fail_lane_yaw
        | fail_sabot_delicate
    )
    any_fail_rugged = (
        fail_collision
        | fail_ejection
        | fail_tire_speed
        | fail_binding_shock
        | fail_nvh_upper
        | fail_aero_lift
        | fail_tire_dlc_slip
        | fail_lane_yaw
        | fail_sabot_rugged
    )

    peak_vram_gb = (torch.cuda.max_memory_allocated(dev) / 1e9) if dev.type == "cuda" else 0.0

    out = {
        "speed_m_s": float(speed_m_s),
        "batch_size": bsz,
        "precision_mode": precision_mode,
        "peak_vram_gb": float(peak_vram_gb),
        "final_bumper_gap_m": bumper_gap.detach().cpu().numpy(),
        "min_bumper_gap_m": min_bumper_gap.detach().cpu().numpy(),
        "cabin_rms_m_s2": cabin_rms_max.detach().cpu().numpy(),
        "peak_chassis_g": peak_chassis_g.detach().cpu().numpy(),
        "peak_jerk_m_s3": peak_jerk.detach().cpu().numpy(),
        "peak_tire_dlc": peak_tire_dlc.detach().cpu().numpy(),
        "peak_slip_deg": peak_slip_deg.detach().cpu().numpy(),
        "peak_lane_exc_m": peak_lane_exc.detach().cpu().numpy(),
        "peak_yaw_pert_deg_s": peak_yaw_pert_deg_s.detach().cpu().numpy(),
        "front_lift_unload_frac": front_lift_unload_frac.detach().cpu().numpy(),
        "peak_sabot_g": peak_sabot_g.detach().cpu().numpy(),
        "peak_sabot_v_m_s": peak_sabot_v.detach().cpu().numpy(),
        "peak_binding_N": peak_binding_N.detach().cpu().numpy(),
        "peak_midspan_Nm": peak_midspan_Nm.detach().cpu().numpy(),
        "peak_roller_N": peak_roller_N.detach().cpu().numpy(),
        "peak_collar_lat_N": peak_collar_lat_N.detach().cpu().numpy(),
        "peak_collar_vert_N": peak_collar_vert_N.detach().cpu().numpy(),
        "peak_wake_shift_m": peak_wake_shift_m.detach().cpu().numpy(),
        "peak_recoil_N": peak_recoil_N.detach().cpu().numpy(),
        "f_shed_hz": f_shed_last.detach().cpu().numpy(),
        "max_lead_heave_m": max_lead_heave.detach().cpu().numpy(),
        "max_lead_pitch_deg": max_lead_pitch_deg.detach().cpu().numpy(),
        "max_lead_roll_deg": max_lead_roll_deg.detach().cpu().numpy(),
        "max_rel_lat_m": max_rel_lat_m.detach().cpu().numpy(),
        "peak_gimbal_deg": peak_gimbal_deg.detach().cpu().numpy(),
        "final_sabot_vel_m_s": s_vel.detach().cpu().numpy(),
        "final_sabot_pos_m": s_pos.detach().cpu().numpy(),
        "fail_flags": {
            "collision": fail_collision.detach().cpu().numpy(),
            "ejection": fail_ejection.detach().cpu().numpy(),
            "tire_speed": fail_tire_speed.detach().cpu().numpy(),
            "binding_shock": fail_binding_shock.detach().cpu().numpy(),
            "nvh_upper": fail_nvh_upper.detach().cpu().numpy(),
            "nvh_comfort": fail_nvh_comfort.detach().cpu().numpy(),
            "aero_lift": fail_aero_lift.detach().cpu().numpy(),
            "tire_dlc_slip": fail_tire_dlc_slip.detach().cpu().numpy(),
            "lane_yaw": fail_lane_yaw.detach().cpu().numpy(),
            "sabot_delicate": fail_sabot_delicate.detach().cpu().numpy(),
            "sabot_rugged": fail_sabot_rugged.detach().cpu().numpy(),
            "any_delicate": any_fail_delicate.detach().cpu().numpy(),
            "any_rugged": any_fail_rugged.detach().cpu().numpy(),
        },
        "traces_100hz": traces,
    }
    return out
