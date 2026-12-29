# Conceptual Visualizations (`assets/renders/`)

> **Important Technical Disclaimer:** All images placed in this directory (chase-car renders, six-panel deployment sequence, structural schematic artwork, and Config H cutaway poster) are **conceptual engineering visualizations** created to communicate system geometry and operational concepts. They are **not** Tier 2 OpenFOAM CFD renders, Tier 3 CalculiX/preCICE FEA stress plots, or Tier 4 proving-ground photography. Verified Phase 1 (Tier 1) quantitative vector figures live strictly in [`../../paper/figures/`](../../paper/figures/).

## Expected Asset Placement & Size Policy

Place conceptual renders directly in this directory using clear, lowercase filenames:
- `chase_car_render_*.png` / `.jpg` — Exterior close-platoon chase-car views
- `deployment_sequence_6panel.png` — Six-panel docking, launch, transit, and undocking sequence
- `structural_schematic_artwork.png` — High-resolution boom/gimbal/collar structural illustration
- `config_h_cutaway_poster.png` — Purpose-Built Transfer Chassis (Config H) cutaway overview

**GitHub Size Guardrail:** Keep every tracked file under **50 MB**. If any poster or high-resolution render exceeds 50 MB, either export a compressed web-resolution copy (`< 15 MB`) for Git or configure Git LFS (`git lfs track "assets/renders/*.png"`) once Git LFS is installed.
