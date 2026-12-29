# Phase 3 (Tier 3): CalculiX & preCICE Fluid-Structure Interaction (FSI) Interface Specification

This directory defines the structural and fluid-structure interaction (FSI) validation interface downstream of Phase 1 (Tier 1 multibody loads) and Phase 2 (Tier 2 OpenFOAM IDDES pressure histories).

## 1. Automated Input Manifest

Phase 1 exports exact structural load envelopes and pneumatic recoil pulse profiles to:
- `../phase1_tier1_multibody/handoff/tier3_fsi_handoff.json`

Each critical corner case includes:
- `peak_midspan_bending_moment_Nm` ($M_{\max}$)
- `peak_roller_normal_force_N` ($N_{\max} = M_{\max} / L_{\text{overlap}}$) and `min_overlap_m`
- `peak_axial_binding_force_N` ($F_{\text{bind},\max}$)
- `dominant_strouhal_band_hz` (for aeroelastic lock-in and modal separation checks against the carbon-fiber boom's first bending eigenfrequency)
- `pneumatic_recoil_pulse_profile` (time-indexed axial recoil force $F_{\text{recoil}}(t)$, sabot transit position $s(t)$, and cushion peak arrest load)
- `collar_peak_lateral_load_N` and `collar_peak_vertical_load_N`

## 2. Two-Tier Structural & FSI Validation Workflow

### Tier 3A: One-Way Transient FEA (`CalculiX ccx`)
- **Model**: Orthotropic carbon-fiber laminated telescoping tubes (`0.144 m` ID / `0.170 m` OD), preloaded recirculating linear roller guide contact pairs (`L_overlap >= 0.45 m`), tail gimbal clevis, and hyperelastic elastomeric nose collar.
- **Loading**: Apply Phase 2 unsteady CFD surface pressures $p(x, \theta, t)$ superposed with Phase 1 pneumatic sabot internal pressure wave and recoil impulse from `tier3_fsi_handoff.json`.
- **Verification Outputs**: Tsai-Wu composite ply reserve factors, linear roller Hertzian contact stress, boom tip deflection, and elastomeric collar fatigue strain.

### Tier 3B: Targeted Two-Way Coupled FSI (`OpenFOAM` + `CalculiX` via `preCICE`)
- **Scope**: Triggered only on corner cases where Tier 3A predicts tip deflection $> 0.1 D_o$ (`> 17 mm`) or where the dominant Strouhal shedding band overlaps within $\pm 20\%$ of the boom's fundamental bending mode.
- **Coupling**: Implicit `IQN-ILS` acceleration in `preCICE` exchanging boom surface forces (CFD $\to$ FEA) and mesh displacements (FEA $\to$ CFD) at $\Delta t = 0.0005\,\text{s}$ to bound aeroelastic vortex-induced flutter margins prior to Tier 4 wind-tunnel and proving-ground testing.
