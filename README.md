# `highway-dynamic-transfer-study`

**Maximum Safe Operating Velocity of Autonomous High-Speed Highway Payload Transfer via an Inline Compliant Telescoping Pneumatic Flying Boom**
*Phase 1 (Tier 1 Multi-Fidelity Multibody, Control, Aero-Wake Surrogate, and Global Sensitivity Study)*

- **Author**: Andrew Dutton-Topper, Sole Proprietor (`Dutton-Topper Devices`)
- **Release Tag**: `v1.0-phase1-tier1`
- **Target Venue Format**: *IEEE Transactions on Intelligent Transportation Systems* (`IEEEtran`)
- **Licenses**: Simulation code, scripts, and configs under **MIT** ([LICENSE](LICENSE)); manuscript text (`paper/manuscript.tex`, `paper/manuscript.md`, `paper/manuscript.pdf`) and publication figures (`paper/figures/`) under **CC-BY-4.0**.

---

## 1. Study Overview, Mission Domain & Multi-Fidelity Roadmap

Following an analytical down-selection across **14 candidate architectures** ([Table 1](phase1_tier1_multibody/results/table1_trade_space_screening.md)), this study isolates **Method 13 (Inline Compliant Telescoping Pneumatic Flying Boom)** for autonomous vehicle-to-vehicle dynamic transfer of a standardized dense `4.536 kg` (`10.0 lb`, swept `4.0–4.54 kg` in Sobol) cylindrical payload (`0.36 m × 0.14 m`) targeting high-urgency standardized-canister missions:
1. **Contested Unmanned Military Convoy Sustainment**: Across both intact strategic expressways / Autobahns (up to `~160 mph / 71.5 m/s`) and degraded theater main supply routes (ISO 8608 Class B & Class C, $\mu = 0.70$) using an EW-resilient `5 ms` narrow-beam optical/IR feedforward link (`15 ms` differential lag) and `2 mm` passive monocular fiducial tracking (RF V2V & RTK-GNSS disabled).
2. **Time-Critical Medical, Industrial, and Dedicated-Corridor Express Relays**: Short-half-life radiopharmaceuticals, blood products, AOG avionics, and dedicated high-speed autonomous corridors where halting a trunk vehicle destroys platoon headway and energy economy. The architecture is engineered specifically for low-volume, time-critical transfers of standardized cylindrical payloads ($\le 14\,\text{cm}$ diameter, $\approx 4.5\,\text{kg}$) between matched cooperative autonomous chassis.

| Phase / Tier | Scope | Status | Directory |
| :--- | :--- | :--- | :--- |
| **Phase 1 (Tier 1)** | GPU-batched twin 14-DOF nonlinear EV multibody dynamics, CACC/MPC, ISO 8608 Class A/B/C road synthesis, online ISO 2631-1 cabin NVH, aero-wake/binding surrogate, polytropic sabot + 52 L plenum, 3-tier abort, Saltelli Sobol GSA, Richardson `dt` convergence, and 7 corner-case handoffs | **Complete (`v1.0-phase1-tier1`)** | `phase1_tier1_multibody/` |
| **Phase 2 (Tier 2)** | Nested scale-resolving OpenFOAM IDDES/SBES or LBM CFD (Stage 1 macroscopic wake + Stage 2 boom/collar sub-domain) parameterized by `handoff/tier2_cfd_handoff.json` | Interface Spec Ready | `phase2_tier2_cfd/` |
| **Phase 3 (Tier 3)** | One-way transient CalculiX FEA & targeted two-way preCICE FSI on boom, linear roller guides, and elastomeric collar parameterized by `handoff/tier3_fsi_handoff.json` | Interface Spec Ready | `phase3_tier3_fsi/` |
| **Phase 4 (Tier 4)** | Moving-belt wind tunnel & closed proving-ground hardware trials | Planned Downstream | — |

---

## 2. Headline Phase 1 (Tier 1) Verified Results (`N = 1,000` Confirmations, 8/8 Pytest Gates Passed)

- **Moving-Frame CUDA Precision Parity (`75 m/s`, `x0 = 4,200 m`)**: `0.0088 mm` (`8.8 µm`) max bumper-gap error vs. full-FP64 global RK4 (`< 0.1 mm`), `0.00013%` sabot G error, `0.00005%` NVH error; peak RTX 3070 Ti VRAM **`1.600 GB`** (`0.828 GB` cached-road, `< 6.0 GB` ceiling).
- **Regime 1 (Fresh Class A, $\mu=0.95$, 50 ms RF V2V + RTK-GNSS)**:
  - Symmetric emergency braking (`Abort Case 1`): Collision wall at **`32.0–34.0 m/s`** (stochastic zero-collision floor below the exact `50.0 m/s` deterministic cliff $\Delta x_{\text{close}} = V\Delta\tau$).
  - Asymmetric lead cap (`7.2 vs 8.5 m/s²`, `Abort Case 2`) + Variant 13B linear roller guides: **`56.0 m/s` calm / `39.0 m/s` crosswind** (`Config P`) and **`55.0 m/s` calm / `49.0 m/s` crosswind** (`Config H`); `R = 1,500 m` curve ablation trims `Config H` crosswind to **`41.0 m/s`**.
  - Uncommanded catastrophic lead fault (`Abort Case 3`): Distinct residual safety floor at **`25.0–25.5 m/s`**.
- **Regime 2 (Fresh Class A, $\mu=0.95$, EW-Resilient 5 ms Optical Link / 15 ms Diff Lag, 2 mm Fiducial)**:
  - `Config H + 13B` clears the `160 mph (71.5 m/s)` corridor target: **`83.0 m/s` (`185.7 mph`, Y-rated tire-speed ceiling) calm** and **`76.5 m/s` (`171.1 mph`, NVH-limited) under `8 m/s` crosswind** across both Abort Cases 1 and 2 (`55.5–56.0 m/s` under Abort Case 3 uncommanded fault).
- **Regime 3 (Degraded Class B & Rough Class C Theater MSRs, $\mu=0.70$, Optical Link, Friction-Scaled 6.2/5.0/6.2 m/s² Braking)**:
  - Tier 3A (`Class B`, `IRI ~ 4.3 m/km`): **`≥ 50.0 m/s` (`≥ 111.8 mph`, right-censored at the `50.0 m/s` Regime 3 upper sweep bound)** unmanned tactical ceiling on `Config H + 13B` across all three abort cases.
  - Tier 3B (`Class C`, `IRI ~ 8.6 m/km`): **`25.5–28.0 m/s` (`57.0–62.6 mph`)** on `Config H + 13B` (`17.5–19.0 m/s` on `Config P + 13B`).
- **Sabot Containment**: **`100.0%`** (`0` uncontained highway ejections across all confirmed runs; `13.83 g` nominal catch `< 15 g` delicate tier, `0.0000 m/s` breech rebound, `<= 42.5 g` abort retention gate).

---

## 3. Hardware & One-Command Reproduction

Audited on a single **Lenovo Legion 5i Pro**:
- **CPU**: Intel Core i7-12700H (`6 P-cores + 8 E-cores`, `torch.set_num_threads(4)`, `max_workers=6`)
- **RAM**: 32 GB DDR5
- **GPU**: NVIDIA GeForce RTX 3070 Ti Laptop GPU (`8 GB VRAM`, Driver `621.47`, CUDA `12.6`, `PyTorch 2.14.1+cu126`, peak VRAM `1.600 GB`, sustained load temp `~52–54 °C`)

```powershell
# 1. Provision isolated hardlinked environment via standalone uv
$env:UV_LINK_MODE = "hardlink"
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python .venv\Scripts\python.exe numpy scipy SALib pytest matplotlib pandas tqdm

# 2. Reproduce complete Phase 1 study end-to-end
.\.venv\Scripts\python.exe run_phase1.py --all
```

---

## 4. Publication Manuscript & Vector Figure Previews (`paper/`)

- Compiled IEEEtran Manuscript: [paper/manuscript.pdf](paper/manuscript.pdf) | [paper/manuscript.tex](paper/manuscript.tex) | [paper/references.bib](paper/references.bib) | [paper/manuscript.md](paper/manuscript.md)
- Automated Phase 2/3 Handoffs: [tier2_cfd_handoff.json](phase1_tier1_multibody/handoff/tier2_cfd_handoff.json), [tier2_cfd_handoff.csv](phase1_tier1_multibody/handoff/tier2_cfd_handoff.csv), [tier3_fsi_handoff.json](phase1_tier1_multibody/handoff/tier3_fsi_handoff.json)
- Hardware & Seed Provenance: [reproducibility/provenance_manifest.json](reproducibility/provenance_manifest.json)

| Figure | File (`paper/figures/`) | Description |
| :-: | :--- | :--- |
| **Fig. 1** | `fig1_method13_schematic.pdf/.png` | Kinematic, 5 ms optical-link, 52 L plenum, and pneumatic control schematic of Method 13 |
| **Fig. 2** | `fig2_trade_space_comparison.pdf/.png` | Analytical ceilings (Methods 1–12, 14) vs. Tier 1 simulated Method 13 envelopes |
| **Fig. 3** | `fig3_regime1_vmax_matrix.pdf/.png` | Regime 1 confirmed $V_{\max}$ matrix (`Config P/H`, `13A/13B`, wind, Abort 1–3) |
| **Fig. 4** | `fig4_three_regime_ladder.pdf/.png` | Unified Three-Regime Operational Ladder (Class C → Class B → Class A RF → 160 mph Optical) |
| **Fig. 5** | `fig5_failure_mode_phase_curves.pdf/.png` | Speed-vs-failure-probability phase curves disaggregated by first limiting failure mode |
| **Fig. 6** | `fig6_sobol_tornado.pdf/.png` | Saltelli Sobol $S_1$ and $S_T$ tornado charts with 95% bootstrap CIs |
| **Fig. 7** | `fig7_diagnostic_traces_100hz.pdf/.png` | 100 Hz diagnostic failure-onset traces at $V_{\max}$ vs. $V_{\max} + 2.5\,\text{m/s}$ |

![Method 13 Schematic](paper/figures/fig1_method13_schematic.png)
![Three-Regime Operational Ladder](paper/figures/fig4_three_regime_ladder.png)

---

## 5. Conceptual Visualizations (`assets/renders/`) & Multi-PC Workflow

- **Conceptual Renders**: Chase-car renders, six-panel deployment sequence artwork, structural schematics, and the Config H cutaway poster belong in [`assets/renders/`](assets/renders/README.md). **Note:** Assets in `assets/renders/` are *conceptual visualizations* for architectural communication—not Tier 2/3 CFD/FSI simulation outputs or Tier 4 proving-ground data. All verified quantitative plots reside in `paper/figures/`.
- **Multi-PC Development & Cluster Handoff**: See [`docs/MULTI_PC_WORKFLOW.md`](docs/MULTI_PC_WORKFLOW.md) for cloning across Windows/Linux workstations without copying `.venv`, recreating the hardlinked `uv` environment, running pre-sweep `pytest` smoke checks, and following branch/tag conventions.

---

## 6. Citation & License

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). Simulation code and configuration files are released under the **MIT License** ([LICENSE](LICENSE)); manuscript prose and publication figures are released under **CC-BY-4.0**.
