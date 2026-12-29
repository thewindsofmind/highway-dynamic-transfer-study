# Maximum Safe Operating Velocity of Autonomous High-Speed Highway Payload Transfer via an Inline Compliant Telescoping Pneumatic Flying Boom

**Author:** Andrew Dutton-Topper (Sole Proprietor, Dutton-Topper Devices)  
**Release:** `v1.0.2-phase1-tier1` (superseding `v1.0-phase1-tier1` and `v1.0.1-phase1-tier1`) | **Target Venue:** *IEEE Transactions on Intelligent Transportation Systems* (`IEEEtran`)  
**Licenses:** MIT (code/configs), CC-BY-4.0 (manuscript text & figures)

## Abstract
This Phase 1 (Tier 1) study isolates Method 13 (Inline Compliant Telescoping Pneumatic Flying Boom) from 14 candidate architectures for autonomous vehicle-to-vehicle transfer of a dense 4.536 kg (10.0 lb) cylindrical canister (0.36 m × 0.14 m) across contested unmanned military convoy sustainment (intact expressways up to ~160 mph / 71.5 m/s and degraded ISO 8608 Class B/C theater MSRs) and time-critical medical/industrial express relays. Using a moving-reference-frame GPU-batched 14-DOF RK4 solver (`8.8 µm` FP32-vs-FP64 gap parity at 75 m/s, `< 1.65 GB` VRAM on RTX 3070 Ti), we establish confirmed $V_{\max}$ envelopes (`N=1,000`, Wilson 95% CIs): Regime 1 symmetric 50 ms RF abort hits a stochastic zero-collision wall at `34.0 m/s` below the exact `50.0 m/s` deterministic cliff ($\Delta x_{\text{close}} = V\Delta\tau$); asymmetric lead brake capping (7.2 vs. 8.5 m/s$^2$) and Variant 13B linear roller guides raise 8 m/s crosswind $V_{\max}$ to `39.0 m/s` (Config P; `56.0 m/s` calm) and `49.0 m/s` (Config H; `55.0 m/s` calm), while uncommanded lead faults leave a `25.0 m/s` residual floor. Replacing RF V2V/RTK-GNSS with an EW-resilient 5 ms optical/IR link (15 ms differential lag) and 2 mm monocular fiducial tracking (Regime 2) lifts Config H + 13B Abort Case 1 $V_{\max}$ to `76.5 m/s` (`171.1 mph`, NVH-limited) under 8 m/s crosswind and `83.0 m/s` (`185.7 mph`, Y-rated tire ceiling) in calm air (with an uncommanded fault floor of `55.5–56.0 m/s`), while sustaining unmanned tactical envelopes of `>= 50.0 m/s` (right-censored at the 50.0 m/s Regime 3 sweep cap on Class B, $\mu=0.70$) and `26.5 m/s` (Class C, $\mu=0.70$).

## Quantitative Hypothesis Verdicts (H1–H6)
- **H1 (CONFIRMED)**: Passive Config P calm cabin ISO 2631-1 RMS tracked exact $\sqrt{V}$ scaling from 0.214 m/s$^2$ at 30 m/s to 0.278 m/s$^2$ at 50 m/s (ratio 1.30 vs. $\sqrt{50/30}=1.29$) and reached 0.452 m/s$^2$ at 70 m/s (with front-axle aero-lift pitch/heave coupling), while flat-diffuser Config H tracked $\sqrt{V}$ across 30–70 m/s (0.191 to 0.297 m/s$^2$, ratio 1.56 vs. 1.53); both remained strictly inside the 0.63 m/s$^2$ upper acceptability bound.
- **H2 (CONFIRMED)**: Under 50 ms RF V2V + brake lag (jitter $\pm 4$ ms) and RTK longitudinal noise, Config H + 13B calm Abort Case 1 hit a zero-collision stochastic wall at $V_{\max} = 34.0$ m/s—consistently below the exact 50.0 m/s deterministic closing cliff ($\Delta x_{\text{close}} = V\Delta\tau$).
- **H3 (CONFIRMED)**: Asymmetric lead brake capping (7.2 vs. 8.5 m/s$^2$) lifted Config H + 13B calm $V_{\max}$ from 34.0 m/s to 55.0 m/s, whereas uncommanded catastrophic lead faults (Abort Case 3) left a distinct residual risk floor at 25.0 m/s.
- **H4 (CONFIRMED)**: Under 8 m/s crosswind (Config H, Abort Case 2), dry polymer bushings (13A) experienced 193.2 N p99 binding drag ($V_{\max} = 35.0$ m/s), whereas preloaded linear roller guides (13B) cut binding drag to 9.0 N and lifted $V_{\max}$ to 49.0 m/s.
- **H5 (CONFIRMED)**: Active commit-or-retain gates achieved 100.0% containment (0 uncontained highway ejections across all confirmed seeds); once abort and binding walls were mitigated, $V_{\max}$ converged on chassis aero/tire and lateral stability limits: 39.0 m/s (Config P) vs. 49.0 m/s (Config H) in 8 m/s crosswind.
- **H6 (CONFIRMED)**: Replacing RF V2V/RTK-GNSS with the 5 ms EW-resilient optical/IR link (15 ms differential lag, 2 mm fiducial) lifted intact Class A Config H + 13B Abort Case 1 $V_{\max}$ to 76.5 m/s (171.1 mph) under 8 m/s crosswind and 83.0 m/s (185.7 mph, Y-rated tire ceiling) in calm air, while sustaining unmanned tactical theater envelopes of $\ge 50.0$ m/s (right-censored at the 50.0 m/s Regime 3 sweep cap) on Class B ($\mu=0.70$) and 26.5 m/s on rough Class C ($\mu=0.70$).

## Figures
1. `figures/fig1_method13_schematic.pdf` / `.png` — Method 13 kinematic, optical-link, and pneumatic schematic
2. `figures/fig2_trade_space_comparison.pdf` / `.png` — Trade-space $V_{\max}$ comparison (Methods 1–14)
3. `figures/fig3_regime1_vmax_matrix.pdf` / `.png` — Regime 1 confirmed $V_{\max}$ matrix ($N=1,000$, Wilson 95% survival CI $\ge 0.990$)
4. `figures/fig4_three_regime_ladder.pdf` / `.png` — Unified three-regime operational envelope ladder (right-censored Regime 3A marked `*`)
5. `figures/fig5_failure_mode_phase_curves.pdf` / `.png` — Speed-vs-failure-probability disaggregated phase curves
6. `figures/fig6_sobol_tornado.pdf` / `.png` — Saltelli Sobol $S_1$ and $S_T$ tornado charts
7. `figures/fig7_diagnostic_traces_100hz.pdf` / `.png` — 100 Hz diagnostic failure-onset traces

## Automated Phase 2 (CFD) & Phase 3 (FSI) Handoff Corner Cases
| Case ID | $V_\infty$ (m/s) | Yaw (deg) | Wake Shift (m) | p99 Gimbal (deg) | p99 Moment (N·m) | p99 Roller (N) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| C1_R1_ConfigP_Calm_Vmax | 56.0 | 0.0 | 0.000 | 5.09 | 8.7 | 38 |
| C2_R1_ConfigP_Wind8_Vmax | 39.0 | 11.6 | 0.523 | 5.17 | 107.5 | 478 |
| C3_R1_ConfigH_Calm_Vmax | 55.0 | 0.0 | 0.000 | 5.36 | 8.3 | 37 |
| C4_R1_ConfigH_Wind8_Vmax | 49.0 | 9.3 | 0.416 | 5.04 | 140.9 | 626 |
| C5_R2_Optical160_Wind8 | 76.5 | 6.0 | 0.267 | 2.12 | 204.0 | 906 |
| C6_R1_CurveR1500_PeakSlip | 41.0 | 11.0 | 0.498 | 5.44 | 116.0 | 516 |
| C7_R3B_ClassC_Rough_PeakGimbal | 26.5 | 16.8 | 0.770 | 1.27 | 62.7 | 278 |

## Reproduction
Reproduce all Phase 1 results, figures, handoff manifests, and the compiled PDF via `python run_phase1.py --all`.
