"""Cooperative longitudinal CACC (with V2V delay & sensor noise) and vectorized lateral MPC."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch


class V2VDelayBuffer:
    """Fixed-capacity GPU ring buffer modeling V2V communication latency + jitter (CUDA-Graph safe)."""

    def __init__(
        self,
        batch_size: int,
        max_delay_steps: int,
        init_lead_accel: float,
        init_lead_v: float,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.cap = max(2, int(max_delay_steps) + 2)
        self.accel_buf = torch.full((self.cap, batch_size), init_lead_accel, device=device, dtype=dtype)
        self.vel_buf = torch.full((self.cap, batch_size), init_lead_v, device=device, dtype=dtype)
        self.ptr = torch.zeros((), device=device, dtype=torch.long)
        self.batch_idx = torch.arange(batch_size, device=device)

    def push_and_read(
        self,
        lead_accel: torch.Tensor,
        lead_vel: torch.Tensor,
        delay_steps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Store current lead signals and read delayed values using GPU-resident pointer."""
        write_idx = self.ptr.expand(self.batch_idx.shape[0])
        self.accel_buf[write_idx, self.batch_idx] = lead_accel
        self.vel_buf[write_idx, self.batch_idx] = lead_vel
        read_idx = torch.remainder(self.ptr - torch.clamp(delay_steps, min=0, max=self.cap - 1), self.cap)
        a_del = self.accel_buf[read_idx, self.batch_idx]
        v_del = self.vel_buf[read_idx, self.batch_idx]
        self.ptr.add_(1).remainder_(self.cap)
        return a_del, v_del


def compute_cacc_longitudinal_cmd(
    gap_meas: torch.Tensor,
    gap_target: torch.Tensor,
    v_rel_meas: torch.Tensor,
    a_lead_delayed: torch.Tensor,
    ctrl_cfg: Dict[str, Any],
) -> torch.Tensor:
    """Cooperative Adaptive Cruise Control (CACC) follower longitudinal command with feedforward."""
    kp = float(ctrl_cfg["cacc_kp"])
    kd = float(ctrl_cfg["cacc_kd"])
    kff = float(ctrl_cfg["cacc_ff_gain"])
    e_gap = gap_meas - gap_target  # positive if gap too large -> follower accelerates
    a_cmd = kff * a_lead_delayed + kp * e_gap + kd * v_rel_meas
    return torch.clamp(a_cmd, min=-8.5, max=3.5)


def compute_lateral_mpc_steer(
    y_meas: torch.Tensor,
    v_lat: torch.Tensor,
    psi_meas: torch.Tensor,
    r: torch.Tensor,
    v_lon: torch.Tensor,
    road_curvature: torch.Tensor,
    f_lat_disturbance_est: torch.Tensor,
    wheelbase: float,
    m_curb: float,
    ctrl_cfg: Dict[str, Any],
) -> torch.Tensor:
    """Vectorized receding-horizon LQR-MPC lateral lane-keeping + disturbance rejection.

    Includes road-curvature kinematic feedforward (L * kappa + understeer compensation)
    and boom/recoil lateral disturbance feedforward.
    """
    ky = float(ctrl_cfg["mpc_ky"])
    kydot = float(ctrl_cfg["mpc_kydot"])
    kpsi = float(ctrl_cfg["mpc_kpsi"])
    kr = float(ctrl_cfg["mpc_kr"])
    kff_dist = float(ctrl_cfg["mpc_disturbance_ff"])

    # Speed-scheduled gain attenuation at high speed for damping stability
    v_safe = torch.clamp(v_lon, min=10.0)
    sched = torch.clamp(35.0 / v_safe, min=0.35, max=1.15)

    # Curvature feedforward (Ackermann + mild understeer gradient ~ 0.0022 rad/(m/s^2))
    a_lat_curve = v_safe * v_safe * road_curvature
    delta_curve_ff = wheelbase * road_curvature + 0.0022 * a_lat_curve

    # Lateral boom/recoil disturbance rejection feedforward
    # Approx cornering stiffness C_af ~ 95,000 N/rad per axle -> delta_ff ~ -F_dist / (2 * C_af)
    delta_dist_ff = -kff_dist * f_lat_disturbance_est / 190000.0

    y_dot_approx = v_safe * psi_meas + v_lat
    delta_fb = -(ky * sched * y_meas + kydot * sched * y_dot_approx + kpsi * sched * psi_meas + kr * sched * (r - v_safe * road_curvature))

    return torch.clamp(delta_curve_ff + delta_dist_ff + delta_fb, min=-0.30, max=0.30)
