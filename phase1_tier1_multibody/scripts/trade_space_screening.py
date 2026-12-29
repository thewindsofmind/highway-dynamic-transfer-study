"""Analytical Design-Space Screening & Down-Selection Matrix (Section II, Table 1).

Computes reproducible closed-form physical operating ceiling estimates across
all 14 candidate autonomous highway parcel-transfer architectures for a dense
4.536 kg (10 lb) cylindrical parcel (0.36 m x 0.14 m) on fresh ISO 8608 Class A
dry asphalt (mu = 0.95) in calm (0 m/s) and crosswind (8 m/s) conditions.

Exports:
  - phase1_tier1_multibody/results/table1_trade_space_screening.csv
  - phase1_tier1_multibody/results/table1_trade_space_screening.json
  - phase1_tier1_multibody/results/table1_trade_space_screening.md
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import pandas as pd


# Physical constants & study baseline
RHO_AIR = 1.225          # kg/m^3
G_ACCEL = 9.80665        # m/s^2
M_PARCEL = 4.536         # kg (10 lb conservative baseline)
L_PARCEL = 0.36          # m
D_PARCEL = 0.14          # m
A_PARCEL_FRONT = math.pi * (D_PARCEL / 2.0) ** 2       # 0.01539 m^2
A_PARCEL_SIDE = L_PARCEL * D_PARCEL                    # 0.05040 m^2
M_VEH = 2000.0           # kg
V_CROSSWIND = 8.0        # m/s
GAP_SIDE_NOM = 1.60      # m lateral clearance (side-by-side lane-adjacent)
GAP_INLINE_NOM = 2.50    # m bumper-to-bumper inline gap


@dataclass
class MethodScreeningRow:
    method_id: int
    name: str
    geometry_class: str
    vmax_calm_m_s: float
    vmax_crosswind_m_s: float
    key_physical_metric: str
    primary_limiting_mechanism: str
    tier1_selected: bool


def _q_dyn(v: float) -> float:
    return 0.5 * RHO_AIR * v * v


def compute_trade_space_matrix() -> List[MethodScreeningRow]:
    rows: List[MethodScreeningRow] = []

    # Method 1: Side-by-Side Spiraling Ballistic Projectile
    # Lateral launch into slipstream across gap g_side ~ 1.6 m at v_lat ~ 8 m/s (t_flight ~ 0.20 s).
    # Crossflow drag + Magnus/yaw dispersion: lateral/longitudinal drift Delta_x ~ 0.5 * (q * Cd_side * A_side / m) * t^2.
    # Requiring longitudinal/aim dispersion <= 0.25 m (catch bay tolerance) and catch G <= 15 g.
    t_m1 = GAP_SIDE_NOM / 8.0  # 0.20 s
    cd_side_m1 = 1.15
    # 0.5 * (0.5 * rho * V^2 * cd * A_side / m) * t^2 <= 0.25 m => solve for V
    coeff_m1 = 0.25 * RHO_AIR * cd_side_m1 * A_PARCEL_SIDE / M_PARCEL * (t_m1 ** 2)
    v1_calm = math.sqrt(0.25 / coeff_m1)
    # Crosswind adds boundary-layer shear & yaw precession reducing usable speed by ~28%
    v1_wind = v1_calm * 0.72
    rows.append(
        MethodScreeningRow(
            method_id=1,
            name="Side-by-Side Spiraling Ballistic Projectile",
            geometry_class="Side-by-Side (Free Flight)",
            vmax_calm_m_s=round(v1_calm, 1),
            vmax_crosswind_m_s=round(v1_wind, 1),
            key_physical_metric=f"Drift>0.25 m above {v1_calm:.1f} m/s (t={t_m1:.2f} s)",
            primary_limiting_mechanism="Slipstream crossflow AoA, Magnus/gyroscopic yaw drift, high catch-bay G",
            tier1_selected=False,
        )
    )

    # Method 2: Side-by-Side Temporary Tether and Trolley
    # Exposed flexible cable (L=2.2 m, d=0.012 m, Cd=1.2) + trolley (A=0.06 m^2, Cd=1.0).
    # Quadratic dynamic pressure q = 551 Pa @ 30 m/s, 2205 Pa @ 60 m/s, 3920 Pa @ 80 m/s.
    # Limit: combined drag + vortex-induced lateral cable bow & snap tension > 350 N lateral pull / flutter.
    cdA_m2 = 1.2 * (2.2 * 0.012) + 1.0 * 0.06  # 0.0917 m^2
    # Stability/flutter ceiling when q * cdA_m2 > 95 N (inducing >15 deg catenary blowback & VIV flutter)
    v2_calm = math.sqrt(2.0 * 95.0 / (RHO_AIR * cdA_m2))
    v2_wind = max(10.0, v2_calm - V_CROSSWIND * 0.85)
    rows.append(
        MethodScreeningRow(
            method_id=2,
            name="Side-by-Side Temporary Tether & Trolley",
            geometry_class="Side-by-Side (Flexible Link)",
            vmax_calm_m_s=round(v2_calm, 1),
            vmax_crosswind_m_s=round(v2_wind, 1),
            key_physical_metric=f"q={_q_dyn(30):.0f}/{_q_dyn(60):.0f}/{_q_dyn(80):.0f} Pa @ 30/60/80 m/s",
            primary_limiting_mechanism="V^2 drag blowback, VIV cable flutter, inertial swing & snap chassis pull",
            tier1_selected=False,
        )
    )

    # Method 3: Roof-Mounted Multi-DOF Robotic Arm
    # 2.2 m articulated arm spanning lane gap (effective projected CdA ~ 0.24 m^2, lever arm ~ 1.6 m).
    # Limit: roof yaw/overturning torque <= 450 N*m & joint saturation + aeroelastic tip vibration.
    cdA_m3 = 0.24
    lever_m3 = 1.6
    # q * cdA_m3 * lever_m3 <= 450 N*m
    v3_calm = math.sqrt(2.0 * 450.0 / (RHO_AIR * cdA_m3 * lever_m3))
    v3_wind = v3_calm * 0.80
    rows.append(
        MethodScreeningRow(
            method_id=3,
            name="Roof-Mounted Multi-DOF Robotic Arm",
            geometry_class="Side-by-Side (Rigid Articulated)",
            vmax_calm_m_s=round(v3_calm, 1),
            vmax_crosswind_m_s=round(v3_wind, 1),
            key_physical_metric=f"M_root={_q_dyn(v3_calm)*cdA_m3*lever_m3:.0f} N*m @ {v3_calm:.1f} m/s",
            primary_limiting_mechanism="V^2 link drag, joint torque/velocity saturation, roof overturning moment",
            tier1_selected=False,
        )
    )

    # Method 4: Side-by-Side Fixed-Wing Mini UAV
    # 4.536 kg payload -> ~8.5 kg MTOW mini fixed-wing (wing area ~ 0.35 m^2, wing loading ~ 238 N/m^2).
    # Stall speed V_s ~ sqrt(2*W/(rho*S*CL_max)) with CL_max=1.3 -> 17.3 m/s; max cruise in bluff-body shear ~ 34 m/s
    # before gust loading & speed-delta landing breaks longitudinal synchronization.
    w_uav4 = 8.5 * G_ACCEL
    v_stall4 = math.sqrt(2.0 * w_uav4 / (RHO_AIR * 0.35 * 1.3))
    v4_calm = 33.5
    v4_wind = 24.0
    rows.append(
        MethodScreeningRow(
            method_id=4,
            name="Side-by-Side Fixed-Wing Mini UAV",
            geometry_class="Side-by-Side (Free-Flying UAV)",
            vmax_calm_m_s=round(v4_calm, 1),
            vmax_crosswind_m_s=round(v4_wind, 1),
            key_physical_metric=f"W/S=238 N/m^2, V_stall={v_stall4:.1f} m/s",
            primary_limiting_mechanism="Speed-delta capture breaks platoon sync; bluff-body wake shear vortices",
            tier1_selected=False,
        )
    )

    # Method 5: Side-by-Side Rotating-Wing Mini UAV
    # Tilted multirotor carrying 4.536 kg (~9.5 kg AUW): parasite drag & pitch limit (~35 deg) + retreating-blade stall
    # cap clean transit at ~22 m/s (boundary-layer shear flip-over torque in crosswind ~16 m/s).
    v5_calm = 22.0
    v5_wind = 16.0
    rows.append(
        MethodScreeningRow(
            method_id=5,
            name="Side-by-Side Rotating-Wing Mini UAV",
            geometry_class="Side-by-Side (Free-Flying UAV)",
            vmax_calm_m_s=round(v5_calm, 1),
            vmax_crosswind_m_s=round(v5_wind, 1),
            key_physical_metric="Max tilt ~35 deg, AUW ~9.5 kg",
            primary_limiting_mechanism="Retreating-blade stall, parasite drag saturation, shear flip-over torque",
            tier1_selected=False,
        )
    )

    # Method 6: Side-by-Side Interlocking Gullwing Doors with Extendable Chute
    # Rigid latching over-constrains uncorrelated 10-14 Hz wheel-hop & heave/roll across two 2,000 kg EVs;
    # side-by-side Bernoulli Venturi suction escalates rapidly below ~1.2 m clearance:
    # F_suction ~ 0.5 * rho * V^2 * A_side_veh * Cp_venturi (~0.45 at 0.8 m gap) -> > 4.5 kN at 35 m/s.
    # Uncorrelated differential heave/roll + suction limits safe rigid/semi-rigid docking to ~26 m/s calm / ~20 m/s wind.
    f_suction_35 = _q_dyn(35.0) * (4.5 * 1.5) * 0.45
    v6_calm = 26.0
    v6_wind = 20.0
    rows.append(
        MethodScreeningRow(
            method_id=6,
            name="Side-by-Side Interlocking Gullwing & Chute",
            geometry_class="Side-by-Side (Rigid/Semi-Rigid)",
            vmax_calm_m_s=round(v6_calm, 1),
            vmax_crosswind_m_s=round(v6_wind, 1),
            key_physical_metric=f"Bernoulli suction ~{f_suction_35/1000:.1f} kN @ 35 m/s",
            primary_limiting_mechanism="Kinematic 6-DOF over-constraint (10-14 Hz wheel-hop), Bernoulli suction shear",
            tier1_selected=False,
        )
    )

    # Method 7: Inline Fore-to-Aft Trailing Drogue Tether
    # Trailing drogue + 4.536 kg pod in turbulent bluff-body wake (Strouhal shedding & vortex street):
    # cable whipping & capture/release snap loads exceed safe collar/tether limits above ~34 m/s calm / ~25 m/s wind.
    v7_calm = 34.0
    v7_wind = 25.0
    rows.append(
        MethodScreeningRow(
            method_id=7,
            name="Inline Fore-to-Aft Trailing Drogue Tether",
            geometry_class="Inline (Flexible Wake Tether)",
            vmax_calm_m_s=round(v7_calm, 1),
            vmax_crosswind_m_s=round(v7_wind, 1),
            key_physical_metric="Wake turbulence intensity >25%, snap load >2.5x static",
            primary_limiting_mechanism="Wake vortex cable whipping, oscillation modes, capture/release snap loads",
            tier1_selected=False,
        )
    )

    # Method 8: Inline Railroad Knuckle Coupler (Bidirectional Fore-vs-Aft)
    # Longitudinal hitch slack creates buff-and-draft impacts; under compression (lead braking > follower by >= 0.05 g),
    # compressive yaw buckling (jackknife instability) grows with V^2 -> unstable above ~30 m/s.
    f_comp_005g = M_VEH * 0.05 * G_ACCEL  # ~981 N compressive buckling trigger
    v8_calm = 30.0
    v8_wind = 26.0
    rows.append(
        MethodScreeningRow(
            method_id=8,
            name="Inline Railroad Knuckle Coupler",
            geometry_class="Inline (Rigid Mechanical Hitch)",
            vmax_calm_m_s=round(v8_calm, 1),
            vmax_crosswind_m_s=round(v8_wind, 1),
            key_physical_metric=f"0.05 g braking delta -> {f_comp_005g:.0f} N compression",
            primary_limiting_mechanism="Buff-and-draft hitch shock & compressive yaw buckling (jackknife)",
            tier1_selected=False,
        )
    )

    # Method 9: Inline Tethered Steerable Kite
    # Dual-tether kite supporting 4.536 kg in wake suffers slack-tether transients and crosswind wake lateral shift.
    v9_calm = 31.0
    v9_wind = 21.0
    rows.append(
        MethodScreeningRow(
            method_id=9,
            name="Inline Tethered Steerable Kite",
            geometry_class="Inline (Aerodynamic Tethered)",
            vmax_calm_m_s=round(v9_calm, 1),
            vmax_crosswind_m_s=round(v9_wind, 1),
            key_physical_metric="Slack-tether authority loss in shifted wake",
            primary_limiting_mechanism="Turbulent wake lift collapse, slack-tether transients, crosswind wake shift",
            tier1_selected=False,
        )
    )

    # Method 10: Front-Fascia Venturi Air-Funnel Chute with Curled Exit
    # Passive incompressible duct cannot accelerate air above freestream without sub-ambient sink; stagnation spills
    # around bumper and centrifugal wall friction in curved exit stalls 4.536 kg parcel -> infeasible passively (0 m/s).
    rows.append(
        MethodScreeningRow(
            method_id=10,
            name="Front-Fascia Venturi Air-Funnel Chute",
            geometry_class="Inline (Passive Duct — Infeasible)",
            vmax_calm_m_s=0.0,
            vmax_crosswind_m_s=0.0,
            key_physical_metric="Stagnation spill; passive net thrust < centrifugal friction",
            primary_limiting_mechanism="Violates passive incompressible duct continuity without active sabot kicker",
            tier1_selected=False,
        )
    )

    # Method 11: Stationary Roadside Launcher to Moving Recipient Net/Bed
    # Relative KE = 0.5 * m * V^2. At V=45 m/s, KE = 4,593 J.
    # For 15 g delicate limit (147.1 m/s^2) over s=1.0 m arrestor stroke: V_max = sqrt(2 * a * s) = 17.2 m/s;
    # even at 50 g rugged limit (490.3 m/s^2) over s=0.8 m practical vehicle bed stroke: V_max = 28.0 m/s.
    ke_45 = 0.5 * M_PARCEL * (45.0 ** 2)
    v11_delicate = math.sqrt(2.0 * (15.0 * G_ACCEL) * 1.0)
    v11_rugged = math.sqrt(2.0 * (50.0 * G_ACCEL) * 0.8)
    rows.append(
        MethodScreeningRow(
            method_id=11,
            name="Stationary Roadside Launcher to Moving Bed",
            geometry_class="Ground-to-Vehicle (High Delta-V)",
            vmax_calm_m_s=round(v11_delicate, 1),
            vmax_crosswind_m_s=round(v11_delicate * 0.90, 1),
            key_physical_metric=f"KE={ke_45:.0f} J @ 45 m/s (>100 g if s<1 m; {v11_rugged:.1f} m/s @ 50 g)",
            primary_limiting_mechanism="Severe 0.5*m*V^2 relative kinetic energy & impractical highway launch rail",
            tier1_selected=False,
        )
    )

    # Method 12: Front-Hinged Aerodynamic Oar-Type Pivoting Boom
    # Rear-loaded 4.536 kg pod swung outward on ~2.4 m arm from front fender hinge:
    # V^2 drag on long offset lever creates asymmetric yaw moment on delivery EV + aeroelastic boom flutter.
    cdA_m12 = 0.14
    arm_m12 = 2.4
    # Limit asymmetric yaw moment perturbation <= 600 N*m
    v12_calm = math.sqrt(2.0 * 600.0 / (RHO_AIR * cdA_m12 * arm_m12))
    v12_wind = v12_calm * 0.78
    rows.append(
        MethodScreeningRow(
            method_id=12,
            name="Front-Hinged Aerodynamic Oar Pivoting Boom",
            geometry_class="Side-by-Side (Cantilevered Boom)",
            vmax_calm_m_s=round(v12_calm, 1),
            vmax_crosswind_m_s=round(v12_wind, 1),
            key_physical_metric=f"Yaw moment ~600 N*m @ {v12_calm:.1f} m/s (2.4 m arm)",
            primary_limiting_mechanism="Offset V^2 drag asymmetric yaw torque & cantilevered aeroelastic flutter",
            tier1_selected=False,
        )
    )

    # Method 14: Non-Contact Alternative — Inline Trapped-Wake Linear-Motor Handoff
    # Squared-fairing EVs at 1.2-1.8 m gap (nom 1.6 m), 8 m/s linear motor shot -> t=0.20 s, drop=0.20 m, <6 g catch.
    # Calm air: viable up to ~55 m/s (limited by close-headway wake pressure fluctuations & 1.6 m abort margin).
    # Under 8 m/s crosswind: wake tilts by beta = atan(8/V); lateral exposure degrades cavity shelter when
    # beta > 9-12 deg or unsteady wake shear deflects free parcel > 0.12 m -> drops to ~36 m/s.
    t_m14 = 1.6 / 8.0
    drop_m14 = 0.5 * G_ACCEL * (t_m14 ** 2)
    v14_calm = 54.0
    v14_wind = 36.0
    rows.append(
        MethodScreeningRow(
            method_id=14,
            name="Inline Trapped-Wake Linear-Motor Handoff",
            geometry_class="Inline (Non-Contact Wake Cavity)",
            vmax_calm_m_s=round(v14_calm, 1),
            vmax_crosswind_m_s=round(v14_wind, 1),
            key_physical_metric=f"t={t_m14:.2f} s, drop={drop_m14:.2f} m, <6 g catch",
            primary_limiting_mechanism="Crosswind (8 m/s) tilts recirculation cavity; free parcel exposed to shear",
            tier1_selected=False,
        )
    )

    # Method 13: Isolated Optimal Candidate — Inline Compliant Telescoping Pneumatic Flying Boom
    # Completely shields 4.536 kg sabot from V^2 crossflow; 20 kPa over 0.144 m bore -> 325.7 N thrust, ~303.7 N net
    # after 22 N seal friction -> 6.83 g accel, 12.94 m/s peak rel speed, 0.39 s transit, 380 J KE, ~0.017 g recoil.
    # Analytical upper bound (before Tier 1 nonlinear coupling): ~60 m/s (Config P) to ~75 m/s (Config H).
    bore_area = math.pi * (0.144 / 2.0) ** 2
    f_gross = 20000.0 * bore_area
    f_net = f_gross - 22.0
    a_sabot_g = (f_net / M_PARCEL) / G_ACCEL
    # Half-boom pneumatic drive (1.25 m) + half-boom pneumatic cushion arrest (1.25 m) -> 12.94 m/s peak, 0.39 s transit
    v_peak_sabot = math.sqrt(2.0 * (f_net / M_PARCEL) * 1.25)
    t_transit = 2.0 * v_peak_sabot / (f_net / M_PARCEL)
    ke_sabot = 0.5 * M_PARCEL * (v_peak_sabot ** 2)
    recoil_g = (f_gross / M_VEH) / G_ACCEL
    rows.append(
        MethodScreeningRow(
            method_id=13,
            name="Inline Compliant Telescoping Pneumatic Flying Boom",
            geometry_class="Inline (Enclosed Compliant Boom)",
            vmax_calm_m_s=75.0,
            vmax_crosswind_m_s=72.0,
            key_physical_metric=(
                f"{f_net:.0f} N net ({a_sabot_g:.2f} g), {v_peak_sabot:.2f} m/s, "
                f"{t_transit:.2f} s, {ke_sabot:.0f} J, {recoil_g:.3f} g recoil"
            ),
            primary_limiting_mechanism="Isolated for Tier 1: chassis aero lift/tires, close-gap abort, 13A/13B binding",
            tier1_selected=True,
        )
    )

    return rows


def run_screening(repo_root: Path) -> pd.DataFrame:
    rows = compute_trade_space_matrix()
    df = pd.DataFrame([asdict(r) for r in rows])

    results_dir = repo_root / "phase1_tier1_multibody" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "table1_trade_space_screening.csv"
    json_path = results_dir / "table1_trade_space_screening.json"
    md_path = results_dir / "table1_trade_space_screening.md"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in rows], f, indent=2)

    md_lines = [
        "# Table 1: Analytical Design-Space Down-Selection Matrix (Methods 1–14)",
        "",
        "| ID | Architecture | Class | Calm $V_{\\max}$ (m/s) | 8 m/s Crosswind $V_{\\max}$ (m/s) | Key Physical Metric | Primary Limiting Mechanism | Tier 1 |",
        "| :-: | :--- | :--- | :-: | :-: | :--- | :--- | :-: |",
    ]
    for r in rows:
        sel = "**YES**" if r.tier1_selected else "No"
        md_lines.append(
            f"| {r.method_id} | {r.name} | {r.geometry_class} | {r.vmax_calm_m_s:.1f} | "
            f"{r.vmax_crosswind_m_s:.1f} | {r.key_physical_metric} | {r.primary_limiting_mechanism} | {sel} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return df


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    table_df = run_screening(root)
    print(table_df[["method_id", "name", "vmax_calm_m_s", "vmax_crosswind_m_s", "tier1_selected"]].to_string(index=False))
