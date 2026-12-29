# Phase 2 (Tier 2): Nested Scale-Resolving OpenFOAM IDDES CFD Interface Specification

This directory defines the standardized handoff interface connecting **Phase 1 (Tier 1 reduced-order multibody + aero-wake surrogate)** to **Phase 2 (Tier 2 scale-resolving OpenFOAM IDDES / SBES CFD)** to be executed on a multi-node home compute cluster.

## 1. Automated Input Manifests

Phase 1 automatically exports the six highest-value critical operating corner cases to:
- `../phase1_tier1_multibody/handoff/tier2_cfd_handoff.json`
- `../phase1_tier1_multibody/handoff/tier2_cfd_handoff.csv`

Each corner-case entry provides exact boundary and geometric parameters derived from Tier 1 Monte Carlo envelopes:
- `case_id`, `chassis_config` (`Config_P` or `Config_H`), `bearing_variant` (`13A` or `13B`), `road_geometry` (`straight` or `curve_R1500m`)
- `freestream_speed_m_per_s` ($V_\infty$)
- `crosswind_speed_m_per_s` ($V_w$) and `relative_yaw_angle_deg` ($\beta = \arctan(V_w / V_\infty)$)
- `bumper_gap_m` ($g_0$) and `wake_lateral_shift_m` ($\Delta y_w$)
- `p99_lead_heave_m`, `p99_lead_pitch_deg`, `p99_lead_roll_deg`, `p99_rel_lateral_offset_m` (99th-percentile vehicle pose offsets for rigid-body mesh placement)
- `dominant_strouhal_band_hz` (`[f_min, f_max]`) and `tier1_unsteady_lateral_force_N` (validation targets for CFD comparison)

## 2. Two-Stage Nested CFD Architecture

### Stage 1: Macroscopic Two-Vehicle Platoon Wake (`snappyHexMesh` + `pimpleFoam` IDDES)
- **Domain**: $12L \times 6W \times 5H$ computational wind tunnel with moving ground plane (`movingWallVelocity = V_inf`), rotating wheel boundary conditions (`rotatingWallVelocity`), and angled inlet velocity vector matching `relative_yaw_angle_deg`.
- **Geometry**: Lead and trailing DrivAer/utility-van bluff bodies positioned at `bumper_gap_m` with 99th-percentile pitch/heave/lateral pose offsets from `tier2_cfd_handoff.json`.
- **Turbulence**: `kOmegaSSTIDDES` with second-order bounded temporal integration ($\Delta t$ selected for $\text{CFL}_{\max} < 1$ in the inter-vehicle shear layer, $y^+ < 1$ on vehicle and boom surfaces).
- **Outputs**: Time-resolved drag/lift coefficients ($C_D, C_{L,f}, C_{L,r}$), gap pressure field, wake lateral deflection $\Delta y_w(x)$, and mapped velocity/pressure boundary patches feeding Stage 2.

### Stage 2: High-Resolution Telescoping Boom & Collar Sub-Domain
- **Domain**: Nested sub-domain enclosing the `0.170 m` OD telescoping carbon boom, tail gimbal fairing, and elastomeric nose collar, driven by Stage 1 sampled inlet shear-layer time histories.
- **Outputs**: Unsteady distributed surface pressure $p(x, \theta, t)$ and viscous shear $\tau_w(x, \theta, t)$ sampled at $\ge 1000\,\text{Hz}$ for direct export to `../phase3_tier3_fsi/`.
