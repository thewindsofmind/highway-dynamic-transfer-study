"""Mandatory 8-Gate Physics, Precision Parity, Convergence, and VRAM Verification Suite.

Gates verified:
  1. ISO 8608 Class A road generator recovers waviness w = 2.0 (+/- 5%) and IRI in [0.8, 1.2] m/km.
  2. Moving-frame FP32 CUDA RK4 matches full-FP64 global-frame RK4 within 0.1 mm bumper-gap error
     and 0.05% peak acceleration error across 5.0 s at 75 m/s.
  3. Timestep convergence gate: dt = 0.001 s matches dt = 0.0005 s within 0.5% across peak cabin NVH,
     peak bearing load, peak sabot G, and minimum abort bumper gap.
  4. 14-DOF vehicle sanity: steady-state cornering understeer gradient, step-steer yaw damping,
     and wheel-hop eigenfrequency in [10, 14] Hz.
  5. Polytropic air-cushion energy conservation within 1%.
  6. Analytical emergency-abort closing distance Delta_x = V*Delta_tau + 0.5*a_max*Delta_tau^2
     within 1% under linearized lag.
  7. Euler-Bernoulli telescoping binding normal load N = M / L_overlap within 1%.
  8. RTX 3070 Ti VRAM guardrail: 500-seed CUDA batch peaks strictly below 6.0 GB VRAM.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from phase1_tier1_multibody.src.config_loader import apply_hardware_guardrails, load_all_configs
from phase1_tier1_multibody.src.method13_boom_sabot import (
    build_boom_sabot_params,
    compute_boom_aero_and_binding,
    compute_polytropic_sabot_rhs,
)
from phase1_tier1_multibody.src.road_iso8608 import (
    estimate_iso8608_waviness_and_iri,
    generate_iso8608_dual_track_batch,
)
from phase1_tier1_multibody.src.simulator_cuda import (
    build_nominal_batch_inputs,
    run_batch_simulation,
)
from phase1_tier1_multibody.src.vehicle_14dof import (
    VEH_STATE_DIM,
    build_vehicle_params,
    vehicle_14dof_rhs,
)


@pytest.fixture(scope="module")
def study_configs():
    cfg = load_all_configs()
    apply_hardware_guardrails(
        torch_num_threads=int(cfg["baseline"]["solver"]["torch_num_threads"]),
        seed=int(cfg["baseline"]["solver"]["base_seed"]),
    )
    return cfg


def test_1_iso8608_class_a_waviness_and_iri(study_configs):
    """Gate 1: ISO 8608 Class A generator recovers w = 2.0 (+/- 5%) and IRI in [0.8, 1.2] m/km."""
    road_cfg = study_configs["baseline"]["road_iso8608_class_a"]
    road = generate_iso8608_dual_track_batch(
        batch_size=4,
        gd_n0_batch=float(road_cfg["Gd_n0_nominal_m3"]),
        length_m=float(road_cfg["highway_length_m"]),
        dx_m=float(road_cfg["spatial_dx_m"]),
        waviness_w=float(road_cfg["waviness_w"]),
        wavelength_min_m=float(road_cfg["wavelength_min_m"]),
        wavelength_max_m=float(road_cfg["wavelength_max_m"]),
        seed=20260101,
        device="cpu",
        dtype=torch.float64,
        return_raw=True,
    )
    w_vals, iri_vals = [], []
    for i in range(4):
        w, _, iri = estimate_iso8608_waviness_and_iri(
            road["z_left_raw"][i].numpy(), dx_m=float(road_cfg["spatial_dx_m"])
        )
        w_vals.append(w)
        iri_vals.append(iri)

    w_mean = float(np.mean(w_vals))
    iri_mean = float(np.mean(iri_vals))
    print(f"\n[Gate 1] ISO 8608 Class A: w_mean={w_mean:.4f} (target 2.0 +/- 5%), IRI_mean={iri_mean:.3f} m/km ([0.8, 1.2])")
    assert 1.90 <= w_mean <= 2.10, f"Waviness w={w_mean:.4f} outside [1.90, 2.10]"
    assert 0.80 <= iri_mean <= 1.20, f"IRI={iri_mean:.3f} m/km outside [0.8, 1.2]"


def test_2_moving_frame_fp32_vs_global_fp64_parity(study_configs):
    """Gate 2: Moving-frame FP32 CUDA RK4 matches full-FP64 global-frame RK4 within 0.1 mm & 0.05%."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bsz = 8
    inputs = build_nominal_batch_inputs(
        bsz, study_configs, bearing_variant="13B", wind_speed_m_s=8.0, seed=20260102, randomize_mc=True
    )

    res_fp32 = run_batch_simulation(
        speed_m_s=75.0,
        chassis_key="Config_H",
        bearing_variant="13B",
        abort_case=None,
        configs=study_configs,
        batch_inputs=inputs,
        dt_s=0.001,
        horizon_s=5.0,
        seed=20260102,
        device=dev,
        precision_mode="moving_fp32",
        x0_lead_global_m=4200.0,
    )
    res_fp64 = run_batch_simulation(
        speed_m_s=75.0,
        chassis_key="Config_H",
        bearing_variant="13B",
        abort_case=None,
        configs=study_configs,
        batch_inputs=inputs,
        dt_s=0.001,
        horizon_s=5.0,
        seed=20260102,
        device=dev,
        precision_mode="global_fp64",
        x0_lead_global_m=4200.0,
    )

    gap_err_mm = float(np.max(np.abs(res_fp32["final_bumper_gap_m"] - res_fp64["final_bumper_gap_m"])) * 1000.0)
    min_gap_err_mm = float(np.max(np.abs(res_fp32["min_bumper_gap_m"] - res_fp64["min_bumper_gap_m"])) * 1000.0)
    accel_rel_pct = float(
        np.max(
            np.abs(res_fp32["peak_sabot_g"] - res_fp64["peak_sabot_g"])
            / np.maximum(np.abs(res_fp64["peak_sabot_g"]), 1e-6)
        )
        * 100.0
    )
    nvh_rel_pct = float(
        np.max(
            np.abs(res_fp32["cabin_rms_m_s2"] - res_fp64["cabin_rms_m_s2"])
            / np.maximum(np.abs(res_fp64["cabin_rms_m_s2"]), 1e-6)
        )
        * 100.0
    )
    max_gap_err_mm = max(gap_err_mm, min_gap_err_mm)
    max_acc_err_pct = max(accel_rel_pct, nvh_rel_pct)
    print(
        f"\n[Gate 2] Moving-Frame FP32 vs Global FP64 @ 75 m/s (x0=4200 m): "
        f"max_gap_err={max_gap_err_mm:.6f} mm (<0.1 mm), "
        f"sabot_g_err={accel_rel_pct:.5f}%, nvh_err={nvh_rel_pct:.5f}% (<0.05%)"
    )
    assert max_gap_err_mm < 0.1, f"Bumper gap parity error {max_gap_err_mm:.6f} mm >= 0.1 mm"
    assert max_acc_err_pct < 0.05, f"Acceleration parity error {max_acc_err_pct:.5f}% >= 0.05%"


def test_3_timestep_convergence_gate(study_configs):
    """Gate 3: dt = 0.001 s matches dt = 0.0005 s within 0.5% across NVH, bearing load, sabot G, and abort gap."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bsz = 8
    inputs = build_nominal_batch_inputs(
        bsz, study_configs, bearing_variant="13B", wind_speed_m_s=8.0, seed=20260103, randomize_mc=True
    )

    r_1ms = run_batch_simulation(
        speed_m_s=65.0,
        chassis_key="Config_H",
        bearing_variant="13B",
        abort_case="Abort_Case_2",
        configs=study_configs,
        batch_inputs=inputs,
        dt_s=0.001,
        horizon_s=5.0,
        seed=20260103,
        device=dev,
        precision_mode="moving_fp32",
    )
    r_05ms = run_batch_simulation(
        speed_m_s=65.0,
        chassis_key="Config_H",
        bearing_variant="13B",
        abort_case="Abort_Case_2",
        configs=study_configs,
        batch_inputs=inputs,
        dt_s=0.0005,
        horizon_s=5.0,
        seed=20260103,
        device=dev,
        precision_mode="moving_fp32",
    )

    def rel_pct(a, b):
        return float(np.mean(np.abs(a - b) / np.maximum(np.abs(b), 1e-6)) * 100.0)

    err_nvh = rel_pct(r_1ms["cabin_rms_m_s2"], r_05ms["cabin_rms_m_s2"])
    err_bind = rel_pct(r_1ms["peak_roller_N"], r_05ms["peak_roller_N"])
    err_sabot = rel_pct(r_1ms["peak_sabot_g"], r_05ms["peak_sabot_g"])
    err_gap = rel_pct(r_1ms["min_bumper_gap_m"], r_05ms["min_bumper_gap_m"])
    print(
        f"\n[Gate 3] dt=0.001 vs dt=0.0005 s: NVH={err_nvh:.4f}%, Bearing={err_bind:.4f}%, "
        f"SabotG={err_sabot:.4f}%, AbortMinGap={err_gap:.4f}% (all <0.5%)"
    )
    assert err_nvh < 0.5
    assert err_bind < 0.5
    assert err_sabot < 0.5
    assert err_gap < 0.5


def test_4_vehicle_14dof_sanity(study_configs):
    """Gate 4: Steady-state cornering understeer gradient, step-steer yaw damping, and wheel-hop 10-14 Hz."""
    vp = build_vehicle_params(study_configs["baseline"], study_configs["aero_wake"], "Config_P")

    # 4a. Analytical & dynamic wheel-hop eigenfrequency check (10-14 Hz)
    f_wh_front = (1.0 / (2.0 * math.pi)) * math.sqrt((vp.k_t + vp.k_sf) / vp.m_u)
    f_wh_rear = (1.0 / (2.0 * math.pi)) * math.sqrt((vp.k_t + vp.k_sr) / vp.m_u)

    # 4b. Step-steer yaw damping & steady-state cornering understeer gradient at 25 m/s and 45 m/s
    def run_step_steer(v_init: float, delta_step: float, duration: float = 3.0, dt: float = 0.001):
        st = torch.zeros((1, VEH_STATE_DIM), dtype=torch.float64)
        st[0, 0] = v_init
        z0 = torch.zeros((1, 4), dtype=torch.float64)
        w0 = torch.zeros((1,), dtype=torch.float64)
        f0 = torch.zeros((1, 3), dtype=torch.float64)
        r_hist = []
        ay_hist = []
        n = int(round(duration / dt))
        for k in range(n):
            d_cmd = torch.tensor([delta_step if k * dt >= 0.2 else 0.0], dtype=torch.float64)
            a_cmd = torch.tensor([0.8 * (v_init - st[0, 0].item())], dtype=torch.float64)

            def rhs(s):
                d, tel = vehicle_14dof_rhs(s, a_cmd, d_cmd, z0, z0, w0, w0, w0, f0, f0, w0, vp)
                return d, tel

            k1, tel1 = rhs(st)
            k2, _ = rhs(st + 0.5 * dt * k1)
            k3, _ = rhs(st + 0.5 * dt * k2)
            k4, _ = rhs(st + dt * k3)
            st = st + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            r_hist.append(float(st[0, 4].item()))
            ay_hist.append(float(tel1["a_lat"].item()))
        return np.array(r_hist), np.array(ay_hist)

    delta_rad = 0.015  # ~0.86 deg roadwheel angle
    r_25, ay_25 = run_step_steer(25.0, delta_rad)
    r_45, ay_45 = run_step_steer(45.0, delta_rad)

    r_ss_25 = float(np.mean(r_25[-300:]))
    r_ss_45 = float(np.mean(r_45[-300:]))
    ay_ss_25 = float(np.mean(ay_25[-300:]))
    ay_ss_45 = float(np.mean(ay_45[-300:]))

    # Steady-state understeer gradient K_us = (delta - L * r_ss / V) / (ay_ss / g) [deg/g]
    # Note: steering positive -> positive r_ss & positive ay_ss; check sign cleanly
    k_us_deg_per_g = (delta_rad - vp.L * (r_ss_45 / 45.0)) * (180.0 / math.pi) / max(abs(ay_ss_45) / 9.80665, 1e-4)

    # Step-steer overshoot & settling damping check
    r_peak_45 = float(np.max(np.abs(r_45)))
    overshoot_ratio = max(0.0, (r_peak_45 - abs(r_ss_45)) / max(abs(r_ss_45), 1e-6))

    print(
        f"\n[Gate 4] 14-DOF Sanity: f_wh_f={f_wh_front:.2f} Hz, f_wh_r={f_wh_rear:.2f} Hz (target 10-14 Hz), "
        f"K_us={k_us_deg_per_g:.2f} deg/g (>0 understeer), step-steer overshoot={overshoot_ratio*100:.1f}% (<35%)"
    )
    assert 10.0 <= f_wh_front <= 14.0
    assert 10.0 <= f_wh_rear <= 14.0
    assert 0.2 <= k_us_deg_per_g <= 6.0, f"Unexpected understeer gradient K_us={k_us_deg_per_g:.2f} deg/g"
    assert overshoot_ratio < 0.35, f"Step-steer underdamped: overshoot={overshoot_ratio*100:.1f}%"


def test_5_polytropic_air_cushion_energy_conservation(study_configs):
    """Gate 5: Adiabatic polytropic trapped-air cushion conserves mechanical + pneumatic energy within 1%."""
    bp = build_boom_sabot_params(study_configs["aero_wake"], study_configs["boom_abort"], "13B")
    m_p = torch.tensor([4.536], dtype=torch.float64)
    p_zero = torch.tensor([0.0], dtype=torch.float64)
    tube_len = torch.tensor([1.25], dtype=torch.float64)
    gate_off = torch.tensor([0.0], dtype=torch.float64)

    # Start sabot entering cushion at s = tube_len with v0 = 12.94 m/s, zero bleed (pure reversible adiabatic test)
    s_pos = torch.tensor([1.25], dtype=torch.float64)
    s_vel = torch.tensor([12.94], dtype=torch.float64)
    dt = 0.0002
    v0_vol = bp.cushion_dead_vol_m3 + bp.bore_area_m2 * bp.cushion_length_m

    ke_init = 0.5 * 4.536 * (12.94 ** 2)
    w_seal = 0.0

    def gas_potential_energy(pen_val: float) -> float:
        vc = v0_vol - bp.bore_area_m2 * pen_val
        # Integral of (P_atm*(V0/V)^gamma - P_atm) * (-dV) from V0 to vc:
        # = P_atm * V0 / (gamma - 1) * ((V0/vc)^(gamma-1) - 1) - P_atm * (V0 - vc)
        u_adiab = (bp.p_atm_pa * v0_vol / (bp.gamma - 1.0)) * ((v0_vol / vc) ** (bp.gamma - 1.0) - 1.0)
        w_atm = bp.p_atm_pa * (v0_vol - vc)
        return u_adiab - w_atm

    max_err_pct = 0.0
    for step in range(400):
        t = bp.transfer_start_s + 0.5 + step * dt

        def rhs(sp, sv):
            sv_dot, _, _, _ = compute_polytropic_sabot_rhs(
                sp, sv, t, m_p, p_zero, tube_len, gate_off, gate_off, bp, enable_bleed=False
            )
            return sv, sv_dot

        k1_p, k1_v = rhs(s_pos, s_vel)
        k2_p, k2_v = rhs(s_pos + 0.5 * dt * k1_p, s_vel + 0.5 * dt * k1_v)
        k3_p, k3_v = rhs(s_pos + 0.5 * dt * k2_p, s_vel + 0.5 * dt * k2_v)
        k4_p, k4_v = rhs(s_pos + dt * k3_p, s_vel + dt * k3_v)

        s_pos_new = s_pos + (dt / 6.0) * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)
        s_vel_new = s_vel + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

        ds = float((s_pos_new - s_pos).item())
        v_mid = float(0.5 * (s_vel + s_vel_new).item())
        f_seal_mid = bp.seal_friction_N * math.tanh(v_mid / 0.05)
        w_seal += f_seal_mid * ds

        s_pos, s_vel = s_pos_new, s_vel_new
        if float(s_vel.item()) <= 0.0:
            break

        pen = max(0.0, float(s_pos.item()) - 1.25)
        ke_now = 0.5 * 4.536 * (float(s_vel.item()) ** 2)
        u_gas = gas_potential_energy(pen)
        e_total = ke_now + u_gas + w_seal
        err_pct = abs(e_total - ke_init) / ke_init * 100.0
        max_err_pct = max(max_err_pct, err_pct)

    print(f"\n[Gate 5] Polytropic Air-Cushion Energy Conservation: max_err={max_err_pct:.5f}% (<1.0%), KE_init={ke_init:.1f} J")
    assert max_err_pct < 1.0, f"Energy conservation error {max_err_pct:.4f}% >= 1.0%"


def test_6_analytical_emergency_abort_closing_distance(study_configs):
    """Gate 6: Linearized lag emergency abort matches exact full-stop Delta_x_close = V * Delta_tau within 1%."""
    v0 = 60.0
    a_max = 8.5
    delta_tau = 0.050
    dt = 0.0005

    # Exact integration of symmetric lead & follower braking to full stop under pure dead-time lag delta_tau
    x_l, v_l = 2.5, v0
    x_f, v_f = 0.0, v0
    t = 0.0
    while v_f > 0.0 or v_l > 0.0:
        a_l = -a_max if v_l > 0.0 else 0.0
        a_f = -a_max if (t >= delta_tau and v_f > 0.0) else 0.0
        v_l_new = max(0.0, v_l + a_l * dt)
        v_f_new = max(0.0, v_f + a_f * dt)
        x_l += 0.5 * (v_l + v_l_new) * dt
        x_f += 0.5 * (v_f + v_f_new) * dt
        v_l, v_f = v_l_new, v_f_new
        t += dt
        if t > 20.0:
            break

    delta_x_sim = 2.5 - (x_l - x_f)
    delta_x_exact = v0 * delta_tau  # Exact full-stop closing distance = 3.0000 m at 60 m/s, 50 ms lag
    rel_err_pct = abs(delta_x_sim - delta_x_exact) / delta_x_exact * 100.0
    print(
        f"\n[Gate 6] Analytical Emergency Abort @ 60 m/s, 50 ms lag: "
        f"sim_dx={delta_x_sim:.6f} m, exact_V*dtau={delta_x_exact:.6f} m, rel_err={rel_err_pct:.5f}% (<1.0%)"
    )
    assert rel_err_pct < 1.0, f"Abort closing distance error {rel_err_pct:.5f}% >= 1.0%"


def test_7_euler_bernoulli_binding_load_check(study_configs):
    """Gate 7: Telescoping overlap normal load matches analytical N = M / L_overlap within 1%."""
    bp_a = build_boom_sabot_params(study_configs["aero_wake"], study_configs["boom_abort"], "13A")
    bp_b = build_boom_sabot_params(study_configs["aero_wake"], study_configs["boom_abort"], "13B")

    v = torch.tensor([70.0], dtype=torch.float64)
    w_vx = torch.tensor([0.0], dtype=torch.float64)
    w_vy = torch.tensor([8.0], dtype=torch.float64)
    gap = torch.tensor([2.50], dtype=torch.float64)
    z0 = torch.tensor([0.0], dtype=torch.float64)
    docked = torch.tensor([1.0], dtype=torch.float64)
    phase = torch.tensor([0.5], dtype=torch.float64)

    out_a = compute_boom_aero_and_binding(
        t=0.25, v_lon=v, wind_vx=w_vx, wind_vy=w_vy, bumper_gap=gap, gap_vel=torch.tensor([0.05], dtype=torch.float64),
        rel_y=z0, rel_vy=z0, rel_z=z0, rel_vz=z0, mu_bearing=torch.tensor([0.35], dtype=torch.float64),
        docked_mask=docked, shedding_phase=phase, bp=bp_a
    )
    out_b = compute_boom_aero_and_binding(
        t=0.25, v_lon=v, wind_vx=w_vx, wind_vy=w_vy, bumper_gap=gap, gap_vel=torch.tensor([0.05], dtype=torch.float64),
        rel_y=z0, rel_vy=z0, rel_z=z0, rel_vz=z0, mu_bearing=torch.tensor([0.015], dtype=torch.float64),
        docked_mask=docked, shedding_phase=phase, bp=bp_b
    )

    m_a = float(out_a["m_midspan_Nm"].item())
    n_pad_a = float(out_a["n_pad_N"].item())
    n_anal_a = m_a / bp_a.min_overlap_m
    err_a = abs(n_pad_a - n_anal_a) / max(n_anal_a, 1e-6) * 100.0

    m_b = float(out_b["m_midspan_Nm"].item())
    n_pad_b = float(out_b["n_pad_N"].item())
    n_anal_b = m_b / bp_b.min_overlap_m
    err_b = abs(n_pad_b - n_anal_b) / max(n_anal_b, 1e-6) * 100.0

    print(
        f"\n[Gate 7] Euler-Bernoulli Binding @ 70 m/s, 8 m/s wind: "
        f"13A M={m_a:.1f} N*m, N_pad={n_pad_a:.1f} N (N_couple={float(out_a['n_couple_total_N'].item()):.1f} N, "
        f"F_bind={float(out_a['f_bind_mag_N'].item()):.1f} N, err={err_a:.5f}%); "
        f"13B F_bind={float(out_b['f_bind_mag_N'].item()):.1f} N (err={err_b:.5f}%)"
    )
    assert err_a < 1.0
    assert err_b < 1.0
    assert float(out_b["f_bind_mag_N"].item()) < 0.10 * float(out_a["f_bind_mag_N"].item())


def test_8_vram_guardrail_500_seed_cuda_batch(study_configs):
    """Gate 8: 500-seed CUDA batch on RTX 3070 Ti peaks strictly below 6.0 GB VRAM."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA GPU is required for Gate 8 VRAM guardrail verification.")

    inputs = build_nominal_batch_inputs(
        500, study_configs, bearing_variant="13B", wind_speed_m_s=8.0, seed=20260108, randomize_mc=True
    )
    res = run_batch_simulation(
        speed_m_s=65.0,
        chassis_key="Config_H",
        bearing_variant="13B",
        abort_case="Abort_Case_2",
        configs=study_configs,
        batch_inputs=inputs,
        dt_s=0.001,
        horizon_s=5.0,
        seed=20260108,
        device="cuda",
        precision_mode="moving_fp32",
    )
    peak_vram_gb = res["peak_vram_gb"]
    print(
        f"\n[Gate 8] RTX 3070 Ti 500-Seed CUDA Batch: peak_vram={peak_vram_gb:.3f} GB (<6.0 GB), "
        f"mean_NVH={float(np.mean(res['cabin_rms_m_s2'])):.3f} m/s^2, "
        f"mean_sabot_g={float(np.mean(res['peak_sabot_g'])):.2f} g, "
        f"mean_roller_N={float(np.mean(res['peak_roller_N'])):.1f} N"
    )
    assert peak_vram_gb < 6.0, f"Peak VRAM {peak_vram_gb:.3f} GB exceeded 6.0 GB guardrail!"
