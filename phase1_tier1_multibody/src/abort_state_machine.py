"""Three-tier emergency abort protocol and active commit-or-retain sabot containment gates.

Abort Cases (injected at 50% transfer completion, sabot mid-tube at peak velocity):
  - Abort_Case_1: Symmetric commanded 8.5 m/s^2 emergency braking, 50 ms combined V2V + brake lag.
  - Abort_Case_2: Asymmetric software-capped lead braking (7.2 m/s^2 lead cap vs 8.5 m/s^2 follower).
  - Abort_Case_3: Uncommanded catastrophic lead fault (instantaneous 8.5 m/s^2 lead decel bypassing cap).
  - None: Nominal clean transfer (no emergency abort).

Also provides closed-form post-horizon stopping-distance verification so collision
cliffs at high highway speeds (where full stopping time V/a_max exceeds 5.0 s) are
captured with exact analytical fidelity without extending the 5,000-step GPU loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import torch

G_ACCEL = 9.80665


@dataclass(frozen=True)
class AbortParams:
    case_key: str
    active: bool
    lead_decel: float
    follower_decel: float
    follower_lag_s: float
    lead_ramp_tau_s: float
    uncommanded_fault: bool
    trigger_sabot_frac: float
    commit_frac_threshold: float
    collar_release_time_s: float
    gate_close_time_s: float
    gate_max_g: float


def build_abort_params(
    boom_cfg: Dict[str, Any],
    abort_case: str | None,
    lead_decel_override: float | None = None,
    follower_decel_override: float | None = None,
    follower_lag_override: float | None = None,
) -> AbortParams:
    ap = boom_cfg["abort_protocol"]
    bg = boom_cfg["boom_geometry"]
    if abort_case is None or abort_case.lower() == "none":
        return AbortParams(
            case_key="None",
            active=False,
            lead_decel=0.0,
            follower_decel=0.0,
            follower_lag_s=float(follower_lag_override if follower_lag_override is not None else ap["combined_v2v_brake_lag_nominal_s"]),
            lead_ramp_tau_s=0.025,
            uncommanded_fault=False,
            trigger_sabot_frac=float(ap["trigger_sabot_fraction"]),
            commit_frac_threshold=float(ap["commit_fraction_threshold"]),
            collar_release_time_s=float(bg["collar_magnetic_release_time_s"]),
            gate_close_time_s=float(ap["breech_muzzle_gate_close_time_s"]),
            gate_max_g=float(ap["gate_arrest_max_g"]),
        )

    c = ap["cases"][abort_case]
    return AbortParams(
        case_key=abort_case,
        active=True,
        lead_decel=float(lead_decel_override if lead_decel_override is not None else c["lead_decel_m_per_s2"]),
        follower_decel=float(follower_decel_override if follower_decel_override is not None else c["follower_decel_m_per_s2"]),
        follower_lag_s=float(follower_lag_override if follower_lag_override is not None else c["follower_lag_s"]),
        lead_ramp_tau_s=float(c["lead_ramp_tau_s"]),
        uncommanded_fault=bool(c["uncommanded_fault"]),
        trigger_sabot_frac=float(ap["trigger_sabot_fraction"]),
        commit_frac_threshold=float(ap["commit_fraction_threshold"]),
        collar_release_time_s=float(bg["collar_magnetic_release_time_s"]),
        gate_close_time_s=float(ap["breech_muzzle_gate_close_time_s"]),
        gate_max_g=float(ap["gate_arrest_max_g"]),
    )


def evaluate_abort_commands(
    t: float,
    t_abort_trigger: torch.Tensor,
    abort_triggered: torch.Tensor,
    sabot_frac_at_abort: torch.Tensor,
    follower_lag_batch: torch.Tensor,
    ap: AbortParams,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute abort braking commands, collar undock flag, and gate arrest flags.

    Returns:
      - lead_a_abort [B]: commanded lead decel (<= 0) when triggered
      - foll_a_abort [B]: commanded follower decel (<= 0) after lag
      - collar_docked [B]: 1.0 while docked, 0.0 after magnetic release
      - gate_arrest_active [B]: 1.0 if muzzle/breech retention gate is arresting sabot
      - gate_decel_m_s2 [B]: target gate arrest deceleration (<= 50 g)
    """
    dt_since = torch.clamp(t - t_abort_trigger, min=0.0)
    trig = abort_triggered > 0.5

    # Lead deceleration command
    lead_a = torch.where(trig, torch.full_like(dt_since, -ap.lead_decel), torch.zeros_like(dt_since))

    # Follower initiates emergency braking after combined V2V + brake actuator lag
    foll_ready = trig & (dt_since >= follower_lag_batch)
    foll_a = torch.where(foll_ready, torch.full_like(dt_since, -ap.follower_decel), torch.zeros_like(dt_since))

    # Commit-or-retain logic:
    # If sabot has passed commit_frac_threshold, hold collar just long enough (~0.18 s) to commit into receiver;
    # otherwise engage retention gate (closing in 15 ms, <= 42 g arrest) and release magnetic collar (< 15 ms).
    retain_mode = trig & (sabot_frac_at_abort < ap.commit_frac_threshold)
    commit_mode = trig & (sabot_frac_at_abort >= ap.commit_frac_threshold)

    gate_active = retain_mode & (dt_since >= ap.gate_close_time_s)
    gate_decel = torch.full_like(dt_since, ap.gate_max_g * G_ACCEL)

    # Collar releases after magnetic release latency in retain mode, or after commit arrival
    released = (retain_mode & (dt_since >= ap.collar_release_time_s)) | (commit_mode & (dt_since >= 0.22))
    collar_docked = torch.where(released, torch.zeros_like(dt_since), torch.ones_like(dt_since))

    return lead_a, foll_a, collar_docked, gate_active.to(dt_since.dtype), gate_decel


def analytical_post_horizon_min_gap(
    gap_end: torch.Tensor,
    v_lead_end: torch.Tensor,
    v_foll_end: torch.Tensor,
    a_lead_decel: float,
    a_foll_decel: float,
) -> torch.Tensor:
    """Exact minimum bumper gap over [t_end, t_full_stop] after the 5.0 s coupled dynamic phase.

    When both vehicles are braking steadily at constant decelerations a_L > 0, a_F > 0
    starting from (gap_end, v_L, v_F), evaluates exact quadratic minimum gap before
    both vehicles come to a complete stop (v = 0).
    """
    a_l = max(a_lead_decel, 1e-3)
    a_f = max(a_foll_decel, 1e-3)
    v_l = torch.clamp(v_lead_end, min=0.0)
    v_f = torch.clamp(v_foll_end, min=0.0)

    # Full-stop gap: g_stop = gap_end + (v_L^2 / (2 a_L)) - (v_F^2 / (2 a_F))
    g_stop = gap_end + (v_l * v_l) / (2.0 * a_l) - (v_f * v_f) / (2.0 * a_f)

    # Check interior extremum while both are still moving:
    # g(t) = gap_end + (v_L - v_F) t + 0.5 * (a_F - a_L) t^2
    # dg/dt = 0 at t* = (v_F - v_L) / (a_F - a_L) if a_F > a_L and 0 < t* < min(v_L/a_L, v_F/a_F)
    t_l_stop = v_l / a_l
    t_f_stop = v_f / a_f
    t_both = torch.minimum(t_l_stop, t_f_stop)

    if a_f > a_l + 1e-6:
        t_star = torch.clamp((v_f - v_l) / (a_f - a_l), min=0.0)
        t_eval = torch.minimum(t_star, t_both)
        g_mid = gap_end + (v_l - v_f) * t_eval + 0.5 * (a_f - a_l) * t_eval * t_eval
        # Also evaluate gap at t_both (when first vehicle stops)
        g_tboth = gap_end + (v_l - v_f) * t_both + 0.5 * (a_f - a_l) * t_both * t_both
        return torch.minimum(torch.minimum(gap_end, g_mid), torch.minimum(g_tboth, g_stop))

    # If a_f <= a_l, gap shrinks monotonically while v_f > v_l -> minimum occurs at full stop or t_both
    g_tboth = gap_end + (v_l - v_f) * t_both + 0.5 * (a_f - a_l) * t_both * t_both
    return torch.minimum(torch.minimum(gap_end, g_tboth), g_stop)
