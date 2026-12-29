"""Vectorized 14-DOF nonlinear autonomous EV multibody dynamics (Config P & Config H).

State vector per vehicle (26 scalars per vehicle in moving frame):
  [0]  v_lon   : longitudinal velocity (m/s)
  [1]  v_lat   : body-frame lateral velocity (m/s)
  [2]  y_lane  : lateral offset from highway lane centerline (m)
  [3]  psi     : heading error relative to road tangent (rad)
  [4]  r       : yaw rate (rad/s)
  [5]  z_s     : sprung mass vertical heave relative to static equilibrium (m)
  [6]  w_s     : sprung heave velocity (m/s)
  [7]  phi     : sprung roll angle (rad)
  [8]  p       : sprung roll rate (rad/s)
  [9]  theta   : sprung pitch angle (rad, positive nose-up)
  [10] q       : sprung pitch rate (rad/s)
  [11..14] z_u : 4 unsprung wheel vertical displacements [FL, FR, RL, RR] (m)
  [15..18] w_u : 4 unsprung wheel vertical velocities [FL, FR, RL, RR] (m/s)
  [19..22] alpha_lag : 4 relaxed tire slip angles [FL, FR, RL, RR] (rad)
  [23] a_act   : first-order lagged longitudinal drivetrain/brake acceleration (m/s^2)
  [24] delta   : rate- & bandwidth-limited front wheel steering angle (rad)
  [25] v_lon_prev_unused : auxiliary longitudinal slip state / brake pressure lag (m/s^2)

All 4 corners follow [FL, FR, RL, RR] ordering:
  x_corner = [+a, +a, -b, -b]
  y_corner = [+tf/2, -tf/2, +tr/2, -tr/2] (ISO SAE-like: +x forward, +y left, +z up)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch

G_ACCEL = 9.80665
VEH_STATE_DIM = 26


@dataclass(frozen=True)
class VehicleParams:
    m_curb: float
    m_s: float
    m_u: float
    L: float
    a: float
    b: float
    track: float
    h_cg: float
    length: float
    width: float
    height: float
    Ixx: float
    Iyy: float
    Izz: float
    R_w: float
    k_t: float
    c_t: float
    tau_act: float
    steer_bw_rad: float
    steer_rate_lim: float
    max_brake: float
    # Suspension
    k_sf: float
    k_sr: float
    k_prog: float
    c_bump: float
    c_rebound: float
    k_arb_f: float
    k_arb_r: float
    c_skyhook: float
    preview_gain: float
    tire_vmax: float
    # Pacejka
    mu_road: float
    B_lat: float
    C_lat: float
    E_lat: float
    B_lon: float
    C_lon: float
    E_lon: float
    relax_y: float
    load_sens: float
    # Aero
    rho_air: float
    A_front: float
    cd0: float
    cl_f_base: float
    cl_r_base: float
    cl_f_onset_v: float
    cl_f_nl_slope: float
    cy_beta: float
    cn_beta: float
    c_roll_beta: float


def build_vehicle_params(
    baseline_cfg: Dict[str, Any],
    aero_cfg: Dict[str, Any],
    chassis_key: str,
    mu_road_override: float | None = None,
    max_brake_override: float | None = None,
) -> VehicleParams:
    vc = baseline_cfg["vehicle_common"]
    cc = baseline_cfg["chassis_configs"][chassis_key]
    pk = vc["pacejka"]
    ap = aero_cfg["chassis_aero_profiles"][cc["aero_profile"]]
    wake = aero_cfg["platoon_wake_surrogate"]
    road = baseline_cfg["road_iso8608_class_a"]
    mu_eff = float(mu_road_override) if mu_road_override is not None else float(road["mu_dry_asphalt"])
    max_brk = float(max_brake_override) if max_brake_override is not None else float(vc["max_brake_decel_m_per_s2"])

    return VehicleParams(
        m_curb=float(vc["curb_mass_kg"]),
        m_s=float(vc["sprung_mass_kg"]),
        m_u=float(vc["unsprung_mass_per_wheel_kg"]),
        L=float(vc["wheelbase_m"]),
        a=float(vc["a_cg_to_front_m"]),
        b=float(vc["b_cg_to_rear_m"]),
        track=float(vc["track_width_m"]),
        h_cg=float(vc["cg_height_m"]),
        length=float(vc["vehicle_length_m"]),
        width=float(vc["vehicle_width_m"]),
        height=float(vc["vehicle_height_m"]),
        Ixx=float(vc["Ixx_kgm2"]),
        Iyy=float(vc["Iyy_kgm2"]),
        Izz=float(vc["Izz_kgm2"]),
        R_w=float(vc["wheel_radius_m"]),
        k_t=float(vc["k_tire_N_per_m"]),
        c_t=float(vc["c_tire_Ns_per_m"]),
        tau_act=float(vc["drivetrain_brake_tau_s"]),
        steer_bw_rad=2.0 * math.pi * float(vc["steering_bw_hz"]),
        steer_rate_lim=float(vc["steering_rate_limit_rad_per_s"]),
        max_brake=max_brk,
        k_sf=float(cc["k_spring_front_N_per_m"]),
        k_sr=float(cc["k_spring_rear_N_per_m"]),
        k_prog=float(cc["k_spring_progressive_N_per_m3"]),
        c_bump=float(cc["c_bump_Ns_per_m"]),
        c_rebound=float(cc["c_rebound_Ns_per_m"]),
        k_arb_f=float(cc["k_arb_front_Nm_per_rad"]),
        k_arb_r=float(cc["k_arb_rear_Nm_per_rad"]),
        c_skyhook=float(cc["skyhook_c_Ns_per_m"]),
        preview_gain=float(cc["preview_gain"]),
        tire_vmax=float(cc["tire_speed_rating_m_per_s"]),
        mu_road=mu_eff,
        B_lat=float(pk["B_lat"]),
        C_lat=float(pk["C_lat"]),
        E_lat=float(pk["E_lat"]),
        B_lon=float(pk["B_lon"]),
        C_lon=float(pk["C_lon"]),
        E_lon=float(pk["E_lon"]),
        relax_y=float(pk["relaxation_length_y_m"]),
        load_sens=float(pk["load_sensitivity_alpha"]),
        rho_air=float(aero_cfg["air_density_kg_per_m3"]),
        A_front=float(wake["frontal_area_m2"]),
        cd0=float(ap["cd0"]),
        cl_f_base=float(ap["cl_front_base"]),
        cl_r_base=float(ap["cl_rear_base"]),
        cl_f_onset_v=float(ap["cl_front_onset_speed_m_per_s"]),
        cl_f_nl_slope=float(ap["cl_front_nonlinear_slope"]),
        cy_beta=float(ap["cy_side_force_per_rad"]),
        cn_beta=float(ap["cn_yaw_moment_per_rad"]),
        c_roll_beta=float(ap["c_roll_moment_per_rad"]),
    )


def static_corner_loads(vp: VehicleParams) -> Tuple[float, float]:
    """Return static vertical load per front wheel and per rear wheel (N)."""
    fz_f = 0.5 * vp.m_curb * G_ACCEL * (vp.b / vp.L)
    fz_r = 0.5 * vp.m_curb * G_ACCEL * (vp.a / vp.L)
    return fz_f, fz_r


def pacejka_lateral_force(
    alpha: torch.Tensor,
    fz: torch.Tensor,
    fz_nom: float,
    fx_req: torch.Tensor,
    vp: VehicleParams,
) -> torch.Tensor:
    """Combined-slip Pacejka Magic Formula with smooth friction ellipse and load sensitivity."""
    fz_pos = torch.clamp(fz, min=50.0)
    # Tire load sensitivity: peak mu decreases gently at very high vertical load
    mu_eff = vp.mu_road * (1.0 - vp.load_sens * ((fz_pos - fz_nom) / max(fz_nom, 1.0)))
    mu_eff = torch.clamp(mu_eff, min=0.55, max=1.08)
    d_peak = mu_eff * fz_pos

    # Friction ellipse coupling with ABS lateral-stability reserve (caps fx_ratio at 0.91 -> >=41% lateral grip)
    fx_ratio = torch.clamp(fx_req / (d_peak + 1e-3), min=-0.91, max=0.91)
    lat_scale = torch.sqrt(torch.clamp(1.0 - fx_ratio * fx_ratio, min=0.17))

    # Standard Pacejka Magic Formula (negative sign: positive slip angle generates restoring Fy)
    bx = vp.B_lat * alpha
    fy_pure = -d_peak * torch.sin(vp.C_lat * torch.atan(bx - vp.E_lat * (bx - torch.atan(bx))))
    return fy_pure * lat_scale


def compute_vehicle_aero(
    v_lon: torch.Tensor,
    v_lat: torch.Tensor,
    wind_vx: torch.Tensor,
    wind_vy: torch.Tensor,
    drag_reduction_frac: torch.Tensor,
    vp: VehicleParams,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute aerodynamic drag, lateral force, front/rear lift, yaw moment, and roll moment."""
    v_rel_x = torch.clamp(v_lon - wind_vx, min=1.0)
    v_rel_y = v_lat - wind_vy
    v_air_sq = v_rel_x * v_rel_x + v_rel_y * v_rel_y
    v_air = torch.sqrt(v_air_sq)
    beta = torch.atan2(-v_rel_y, v_rel_x)  # relative aerodynamic yaw angle (rad), positive wind from right
    q_dyn = 0.5 * vp.rho_air * v_air_sq

    # Close-platoon drag reduction + mild crosswind drag rise
    cd_eff = vp.cd0 * (1.0 - drag_reduction_frac) * (1.0 + 0.014 * torch.abs(beta) * (180.0 / math.pi))
    f_drag = q_dyn * vp.A_front * cd_eff

    # Front-axle lift: smooth softplus ramp above onset speed for utility-van Config P
    excess_v = torch.nn.functional.softplus((v_air - vp.cl_f_onset_v) * 0.35) / 0.35
    cl_f = vp.cl_f_base + vp.cl_f_nl_slope * excess_v
    cl_r = vp.cl_r_base
    f_lift_f = q_dyn * vp.A_front * cl_f
    f_lift_r = q_dyn * vp.A_front * cl_r

    # Crosswind side force, yaw moment, roll moment
    f_side = q_dyn * vp.A_front * vp.cy_beta * beta
    m_yaw = q_dyn * vp.A_front * vp.L * vp.cn_beta * beta
    m_roll = q_dyn * vp.A_front * vp.height * vp.c_roll_beta * beta

    return f_drag, f_side, f_lift_f, f_lift_r, m_yaw, m_roll


def build_vehicle_device_cache(vp: VehicleParams, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    """Pre-allocate constant corner geometry, stiffness, and static load tensors on GPU."""
    half_t = 0.5 * vp.track
    fz_f0, fz_r0 = static_corner_loads(vp)
    return {
        "x_c": torch.tensor([[vp.a, vp.a, -vp.b, -vp.b]], device=device, dtype=dtype),
        "y_c": torch.tensor([[half_t, -half_t, half_t, -half_t]], device=device, dtype=dtype),
        "k_lin": torch.tensor([[vp.k_sf, vp.k_sf, vp.k_sr, vp.k_sr]], device=device, dtype=dtype),
        "fz_stat": torch.tensor([[fz_f0, fz_f0, fz_r0, fz_r0]], device=device, dtype=dtype),
        "fx_dist": torch.tensor([[0.225, 0.225, 0.275, 0.275]], device=device, dtype=dtype),
    }


def vehicle_14dof_rhs(
    state: torch.Tensor,
    a_cmd: torch.Tensor,
    delta_cmd: torch.Tensor,
    z_road: torch.Tensor,
    zdot_road: torch.Tensor,
    wind_vx: torch.Tensor,
    wind_vy: torch.Tensor,
    drag_reduction_frac: torch.Tensor,
    f_ext_body: torch.Tensor,
    m_ext_body: torch.Tensor,
    road_curvature: torch.Tensor,
    vp: VehicleParams,
    actuator_override_tau: torch.Tensor | None = None,
    cache: Dict[str, torch.Tensor] | None = None,
    v_frame_ref: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Evaluate 14-DOF vehicle state derivatives [B, 26] and telemetry outputs.

    Note: state[:, 0] stores longitudinal velocity relative to moving reference frame
    speed `v_frame_ref` (so v_lon = v_frame_ref + state[:, 0]). Setting v_frame_ref = V_0
    keeps state[:, 0] near 0 in cruise, preventing FP32 ULP truncation at 75+ m/s.
    """
    bsz = state.shape[0]
    dev = state.device
    dtp = state.dtype
    c = cache if cache is not None else build_vehicle_device_cache(vp, dev, dtp)

    v_lon = torch.clamp(state[:, 0] + v_frame_ref, min=0.0)
    v_lat = state[:, 1]
    psi = state[:, 3]
    r = state[:, 4]
    z_s = state[:, 5]
    w_s = state[:, 6]
    phi = state[:, 7]
    p = state[:, 8]
    theta = state[:, 9]
    q = state[:, 10]
    z_u = state[:, 11:15]
    w_u = state[:, 15:19]
    alpha_lag = state[:, 19:23]
    a_act = state[:, 23]
    delta = state[:, 24]

    x_c = c["x_c"]
    y_c = c["y_c"]
    k_lin = c["k_lin"]
    fz_stat = c["fz_stat"]

    z_sc = z_s.unsqueeze(1) + y_c * phi.unsqueeze(1) - x_c * theta.unsqueeze(1)
    w_sc = w_s.unsqueeze(1) + y_c * p.unsqueeze(1) - x_c * q.unsqueeze(1)

    deflect = z_u - z_sc
    deflect_vel = w_u - w_sc

    f_spring = k_lin * deflect + vp.k_prog * (deflect * deflect * deflect)

    blend = torch.sigmoid(deflect_vel * 25.0)
    c_eff = vp.c_rebound + (vp.c_bump - vp.c_rebound) * blend
    f_damp = c_eff * deflect_vel

    f_active = -vp.c_skyhook * w_sc - vp.preview_gain * (0.28 * k_lin * z_road)

    roll_def_f = (deflect[:, 0] - deflect[:, 1]) / vp.track
    roll_def_r = (deflect[:, 2] - deflect[:, 3]) / vp.track
    f_arb_f = (vp.k_arb_f * roll_def_f) / vp.track
    f_arb_r = (vp.k_arb_r * roll_def_r) / vp.track
    f_arb = torch.stack([f_arb_f, -f_arb_f, f_arb_r, -f_arb_r], dim=1)

    f_susp = f_spring + f_damp + f_active + f_arb

    f_drag, f_side_aero, f_lift_f, f_lift_r, m_yaw_aero, m_roll_aero = compute_vehicle_aero(
        v_lon, v_lat, wind_vx, wind_vy, drag_reduction_frac, vp
    )

    fz_dyn = vp.k_t * (z_road - z_u) + vp.c_t * (zdot_road - w_u)
    fz_total = torch.clamp(fz_stat + fz_dyn, min=0.0)

    fz_s_net = torch.sum(f_susp, dim=1) + f_lift_f + f_lift_r + f_ext_body[:, 2]
    w_s_dot = fz_s_net / vp.m_s

    tau_eff = vp.tau_act if actuator_override_tau is None else actuator_override_tau
    a_cmd_clamped = torch.clamp(a_cmd, min=-vp.max_brake, max=4.5)
    a_act_dot = (a_cmd_clamped - a_act) / tau_eff

    delta_cmd_clamped = torch.clamp(delta_cmd, min=-0.35, max=0.35)
    delta_dot = torch.clamp(vp.steer_bw_rad * (delta_cmd_clamped - delta), min=-vp.steer_rate_lim, max=vp.steer_rate_lim)

    fx_tire_total = vp.m_curb * a_act
    fx_cap = vp.mu_road * torch.sum(fz_total, dim=1)
    fx_tire_total = torch.clamp(fx_tire_total, min=-fx_cap, max=fx_cap)
    fx_wheels = fx_tire_total.unsqueeze(1) * c["fx_dist"]

    v_safe = torch.clamp(v_lon, min=2.0)
    vy_f = v_lat + vp.a * r
    vy_r = v_lat - vp.b * r
    alpha_f_ss = torch.atan2(vy_f, v_safe) - delta
    alpha_r_ss = torch.atan2(vy_r, v_safe)
    alpha_ss = torch.stack([alpha_f_ss, alpha_f_ss, alpha_r_ss, alpha_r_ss], dim=1)
    alpha_dot = (v_safe.unsqueeze(1) / vp.relax_y) * (alpha_ss - alpha_lag)

    fz_nom_avg = 0.25 * vp.m_curb * G_ACCEL
    fy_wheels = pacejka_lateral_force(alpha_lag, fz_total, fz_nom_avg, fx_wheels, vp)

    fx_net = fx_tire_total + f_ext_body[:, 0]
    v_lon_dot = fx_net / vp.m_curb + v_lat * r
    v_lon_dot = torch.where((v_lon <= 0.05) & (v_lon_dot < 0.0), torch.zeros_like(v_lon_dot), v_lon_dot)

    # Smoothly scale lateral/yaw tire dynamics to static standstill damping as v_lon -> 0 (prevents post-stop yaw artifact)
    move_blend = torch.clamp((v_lon - 0.5) / 2.5, min=0.0, max=1.0)
    fy_tire_total = torch.sum(fy_wheels, dim=1) * move_blend
    fy_net = fy_tire_total + (f_side_aero + f_ext_body[:, 1]) * move_blend
    v_lat_dot = (fy_net / vp.m_curb - v_lon * r) * move_blend - (1.0 - move_blend) * 12.0 * v_lat

    mz_tires = (vp.a * (fy_wheels[:, 0] + fy_wheels[:, 1]) - vp.b * (fy_wheels[:, 2] + fy_wheels[:, 3])) * move_blend
    r_dot = ((mz_tires + (m_yaw_aero + m_ext_body[:, 2]) * move_blend) / vp.Izz) * move_blend - (1.0 - move_blend) * 12.0 * r

    a_lat_body = fy_net / vp.m_curb
    a_lon_body = fx_net / vp.m_curb
    mx_susp = torch.sum(y_c * f_susp, dim=1)
    mx_net = mx_susp + vp.m_s * a_lat_body * (vp.h_cg * 0.65) + m_roll_aero + m_ext_body[:, 0]
    p_dot = mx_net / vp.Ixx

    my_susp = torch.sum(-x_c * f_susp, dim=1)
    my_aero_lift = -vp.a * f_lift_f + vp.b * f_lift_r
    my_net = my_susp + my_aero_lift - vp.m_s * a_lon_body * (vp.h_cg * 0.65) + m_ext_body[:, 1]
    q_dot = my_net / vp.Iyy

    w_u_dot = (fz_dyn - f_susp) / vp.m_u

    y_lane_dot = v_lon * torch.sin(psi) + v_lat * torch.cos(psi)
    psi_dot = r - v_lon * road_curvature

    deriv = torch.empty_like(state)
    deriv[:, 0] = v_lon_dot
    deriv[:, 1] = v_lat_dot
    deriv[:, 2] = y_lane_dot
    deriv[:, 3] = psi_dot
    deriv[:, 4] = r_dot
    deriv[:, 5] = w_s
    deriv[:, 6] = w_s_dot
    deriv[:, 7] = p
    deriv[:, 8] = p_dot
    deriv[:, 9] = q
    deriv[:, 10] = q_dot
    deriv[:, 11:15] = w_u
    deriv[:, 15:19] = w_u_dot
    deriv[:, 19:23] = alpha_dot
    deriv[:, 23] = a_act_dot
    deriv[:, 24] = delta_dot
    deriv[:, 25] = 0.0

    telemetry = {
        "a_lon": a_lon_body,
        "a_lat": a_lat_body,
        "a_vert": w_s_dot,
        "fz_wheels": fz_total,
        "alpha_wheels": alpha_lag,
    }
    return deriv, telemetry
