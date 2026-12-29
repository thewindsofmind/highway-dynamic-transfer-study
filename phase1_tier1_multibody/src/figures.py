"""Generate 7 Publication-Grade Vector Figures (300-DPI PDF & PNG, IEEE Serif, Okabe-Ito Palette).

Figures generated in paper/figures/:
  1. fig1_method13_schematic.pdf/.png          — Kinematic, optical-link, & pneumatic schematic of Method 13
  2. fig2_trade_space_comparison.pdf/.png      — Analytical Methods 1-12 & 14 vs Tier 1 Method 13 envelopes
  3. fig3_regime1_vmax_matrix.pdf/.png         — Regime 1 V_max matrix (Config P/H, 13A/13B, wind, Abort 1-3) + Wilson CIs
  4. fig4_three_regime_ladder.pdf/.png         — Three-Regime Operational Ladder (3B -> 3A -> R1 -> R2 160 mph Optical)
  5. fig5_failure_mode_phase_curves.pdf/.png   — Speed vs failure probability disaggregated by first limiting mode
  6. fig6_sobol_tornado.pdf/.png               — Saltelli Sobol S1 & ST tornado charts with 95% bootstrap error bars
  7. fig7_diagnostic_traces_100hz.pdf/.png     — 100 Hz diagnostic failure-onset traces at V_max vs V_max + 2.5 m/s
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Colorblind-safe Okabe-Ito palette
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#666666",
}


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.75,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1_schematic(fig_dir: Path) -> None:
    """Figure 1: Kinematic, optical-link, and pneumatic schematic of Method 13."""
    fig, (ax_top, ax_plan) = plt.subplots(2, 1, figsize=(7.1, 4.7), gridspec_kw={"height_ratios": [1.15, 0.95]})
    fig.subplots_adjust(hspace=0.34)

    # --- Panel A: Side Elevation (Kinematics, Pneumatic Boom, 52 L Plenum, Gates, Optical Link) ---
    ax = ax_top
    ax.set_xlim(-0.5, 12.7)
    ax.set_ylim(-0.48, 3.05)
    ax.axis("off")
    ax.set_title("(a) Side Elevation: Compliant Telescoping Pneumatic Flying Boom & Commit-or-Retain Gates", fontweight="bold", loc="left")

    # Road surface
    ax.plot([-0.3, 12.5], [0.0, 0.0], color=OKABE_ITO["black"], lw=1.4)
    for xh in np.linspace(-0.2, 12.3, 38):
        ax.plot([xh, xh - 0.14], [0.0, -0.14], color=OKABE_ITO["gray"], lw=0.6)
    ax.text(6.1, -0.34, r"ISO 8608 Class A / B / C Highway Surface (Moving Reference Frame $X_{\mathrm{lead}}$ in FP64)", ha="center", fontsize=7.4)

    # Trailing Recipient EV (left, x = 0.2 to 5.05) and Lead Delivery EV (right, x = 7.55 to 12.40) -> gap = 2.50 m
    foll_body = patches.FancyBboxPatch((0.2, 0.35), 4.85, 1.38, boxstyle="round,pad=0.06,rounding_size=0.18",
                                       fc="#DCEEF8", ec=OKABE_ITO["blue"], lw=1.3)
    lead_body = patches.FancyBboxPatch((7.55, 0.35), 4.85, 1.38, boxstyle="round,pad=0.06,rounding_size=0.18",
                                       fc="#E2F4EC", ec=OKABE_ITO["green"], lw=1.3)
    ax.add_patch(foll_body)
    ax.add_patch(lead_body)
    for wx in [1.1, 4.15, 8.45, 11.5]:
        ax.add_patch(patches.Circle((wx, 0.34), 0.33, fc="#333333", ec="black", lw=0.8))
        ax.add_patch(patches.Circle((wx, 0.34), 0.14, fc="#BBBBBB", ec="black", lw=0.5))

    ax.text(2.4, 1.46, "Trailing Recipient EV\n(14-DOF, CACC + Lateral MPC)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=OKABE_ITO["blue"])
    ax.text(10.0, 1.46, "Lead Delivery EV\n" + r"(14-DOF, Asym. Cap $7.2\ \mathrm{m/s}^2$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=OKABE_ITO["green"])

    # 52 L Receiver Dead Plenum inside follower nose
    plenum = patches.Rectangle((3.55, 0.72), 1.35, 0.48, fc="#FFF2CC", ec=OKABE_ITO["orange"], lw=1.1, ls="--")
    ax.add_patch(plenum)
    ax.text(4.22, 0.96, "52 L Plenum\n+ Bleed Orifice", ha="center", va="center", fontsize=6.7, color="#8A5A00")

    # Elastomeric electro-permanent magnetic nose collar (x = 5.05)
    collar = patches.Polygon([[4.95, 0.75], [5.25, 0.68], [5.25, 1.24], [4.95, 1.17]], fc=OKABE_ITO["orange"], ec="black", lw=0.9)
    ax.add_patch(collar)

    # Outer carbon boom attached to lead tail gimbal (x = 7.55 to 6.10) & inner telescoping tube (x = 6.55 to 5.18) -> overlap >= 0.45 m
    outer_tube = patches.Rectangle((6.05, 0.84), 1.50, 0.24, fc="#444444", ec="black", lw=1.0)
    inner_tube = patches.Rectangle((5.18, 0.87), 1.42, 0.18, fc="#888888", ec="black", lw=0.9)
    ax.add_patch(outer_tube)
    ax.add_patch(inner_tube)

    # Overlap highlight (x = 6.05 to 6.60)
    ov_box = patches.Rectangle((6.05, 0.81), 0.55, 0.30, fc="none", ec=OKABE_ITO["vermilion"], lw=1.3, ls=":")
    ax.add_patch(ov_box)

    # Sabot inside tube (0.36 m x 0.14 m)
    sabot = patches.FancyBboxPatch((6.65, 0.89), 0.42, 0.14, boxstyle="round,pad=0.01,rounding_size=0.05",
                                   fc=OKABE_ITO["vermilion"], ec="black", lw=0.8)
    ax.add_patch(sabot)
    ax.annotate("", xy=(6.22, 0.96), xytext=(6.62, 0.96), arrowprops=dict(arrowstyle="->", color="white", lw=1.1))

    # 2-DOF Tail Gimbal (x = 7.55) & Pneumatic Breech (20 kPa)
    gimbal = patches.Circle((7.55, 0.96), 0.14, fc=OKABE_ITO["purple"], ec="black", lw=0.9)
    ax.add_patch(gimbal)
    breech = patches.Rectangle((7.69, 0.80), 0.85, 0.32, fc="#E8DAEF", ec=OKABE_ITO["purple"], lw=1.0)
    ax.add_patch(breech)
    ax.text(8.11, 0.96, "20 kPa\nBreech", ha="center", va="center", fontsize=6.5)

    # Commit-or-retain gates at breech (x=7.55) and muzzle (x=5.20)
    ax.plot([5.24, 5.24], [0.74, 1.18], color=OKABE_ITO["vermilion"], lw=2.0)
    ax.plot([7.44, 7.44], [0.74, 1.18], color=OKABE_ITO["vermilion"], lw=2.0)

    # Optical/IR tail-to-nose link (5 ms) & 2 mm fiducial (cleanly above roofline)
    ax.annotate("", xy=(5.08, 1.62), xytext=(7.52, 1.62),
                arrowprops=dict(arrowstyle="<->", color=OKABE_ITO["sky"], lw=1.6, ls="--"))
    ax.text(6.30, 1.72, "5 ms Optical/IR Link\n+ 2 mm Fiducial", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=OKABE_ITO["blue"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    # Annotations (cleanly separated horizontally with zero text overlap)
    ax.annotate("Magnetic Collar\n(<15 ms) & Muzzle Gate", xy=(5.14, 1.22), xytext=(2.40, 2.52),
                ha="center", fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate(r"Telescoping Overlap $\geq 0.45$ m" + "\n(13B Linear Roller Guides,\n0.60 m Zero-Axial Stroke)", xy=(6.32, 1.13), xytext=(6.30, 2.50),
                ha="center", fontsize=6.7, arrowprops=dict(arrowstyle="->", lw=0.8, color=OKABE_ITO["vermilion"]))
    ax.annotate("2-DOF Tail Gimbal &\nBreech Retain Gate", xy=(7.55, 1.12), xytext=(10.10, 2.54),
                ha="center", fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("", xy=(5.05, 0.25), xytext=(7.55, 0.25), arrowprops=dict(arrowstyle="<->", lw=1.0))
    ax.text(6.30, 0.31, r"$g_0 = 2.50$ m" + "\n(Wake Cavity)", ha="center", va="bottom", fontsize=6.7)

    # Motion arrow (cleanly separated from text)
    ax.annotate("", xy=(12.35, 1.98), xytext=(10.45, 1.98),
                arrowprops=dict(arrowstyle="->", lw=1.4, color="black"))
    ax.text(11.40, 2.08, r"$V = 15$–$75$ m/s ($\approx 160$ mph)", ha="center", fontsize=6.9, fontweight="bold")

    # --- Panel B: Plan View (Crosswind Wake Deflection & Shear-Layer Vortex Shedding) ---
    ax2 = ax_plan
    ax2.set_xlim(-0.5, 12.7)
    ax2.set_ylim(-1.65, 1.7)
    ax2.axis("off")
    ax2.set_title(r"(b) Plan View: Close-Platoon Wake Cavity & 8 m/s Crosswind Lateral Shift ($\beta \approx 6.5^\circ$ @ 70 m/s)", fontweight="bold", loc="left")

    # Vehicles in plan view
    ax2.add_patch(patches.Rectangle((0.2, -0.95), 4.85, 1.90, fc="#DCEEF8", ec=OKABE_ITO["blue"], lw=1.2))
    ax2.add_patch(patches.Rectangle((7.55, -0.95), 4.85, 1.90, fc="#E2F4EC", ec=OKABE_ITO["green"], lw=1.2))
    ax2.text(2.6, 0.0, "Trailing Recipient EV", ha="center", va="center", fontsize=7.8, color=OKABE_ITO["blue"], fontweight="bold")
    ax2.text(10.0, 0.0, "Lead Delivery EV", ha="center", va="center", fontsize=7.8, color=OKABE_ITO["green"], fontweight="bold")

    # Shifted wake polygon (tilted upward/leftward by ~0.29 m across 2.5 m gap)
    wake_poly = patches.Polygon([[7.55, -0.95], [7.55, 0.95], [5.05, 1.28], [5.05, -0.62]],
                                fc="#F0E442", alpha=0.25, ec=OKABE_ITO["orange"], lw=1.1, ls="--")
    ax2.add_patch(wake_poly)
    ax2.text(6.30, 0.65, "Deflected Wake Core\n(Up to 22% Drag Red.)", ha="center", fontsize=6.8, color="#8A5A00")

    # Carbon boom (0.170 m OD) centered on vehicle axis
    ax2.add_patch(patches.Rectangle((5.05, -0.10), 2.50, 0.20, fc="#555555", ec="black", lw=0.9))
    ax2.text(6.30, -0.34, "0.170 m OD Boom Flank Exposed to\n" + r"5–15 Hz Shear Layer ($\approx 255$ N, $\approx 159$ N$\cdot$m)", ha="center", va="top", fontsize=6.7, color=OKABE_ITO["vermilion"],
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80))

    # Crosswind arrows from bottom (+y)
    for xw in [5.5, 6.3, 7.1]:
        ax2.annotate("", xy=(xw, -0.88), xytext=(xw, -1.45),
                     arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=1.3))
    ax2.text(6.3, -1.58, r"8 m/s Steady Crosswind $\rightarrow$ Lateral Wake Shift $\Delta y_w \approx 0.29$ m", ha="center", fontsize=7.2, color=OKABE_ITO["vermilion"], fontweight="bold")

    _save_fig(fig, fig_dir, "fig1_method13_schematic")


def make_fig2_trade_space(repo_root: Path, fig_dir: Path, all_rows: Dict[str, Dict[str, Any]]) -> None:
    """Figure 2: Trade-space V_max comparison contrasting Methods 1-12 & 14 against Tier 1 Method 13."""
    df_t1 = pd.read_csv(repo_root / "phase1_tier1_multibody" / "results" / "table1_trade_space_screening.csv")
    # Drop analytical row 13 and append Tier 1 simulated Method 13 envelopes cleanly
    df_other = df_t1[df_t1["method_id"] != 13].copy()

    short_names = {
        1: "M1: Side-by-Side Ballistic Projectile",
        2: "M2: Side-by-Side Tether & Trolley",
        3: "M3: Roof Multi-DOF Robotic Arm",
        4: "M4: Side-by-Side Fixed-Wing UAV",
        5: "M5: Side-by-Side Rotating-Wing UAV",
        6: "M6: Interlocking Gullwing & Chute",
        7: "M7: Inline Trailing Drogue Tether",
        8: "M8: Inline Railroad Knuckle Coupler",
        9: "M9: Inline Tethered Steerable Kite",
        10: "M10: Front-Fascia Venturi Funnel",
        11: "M11: Stationary Roadside Launcher",
        12: "M12: Front-Hinged Pivoting Oar Boom",
        14: "M14: Inline Trapped-Wake Linear Motor",
    }
    labels = [short_names.get(int(r["method_id"]), f"M{int(r['method_id'])}: {str(r['name'])}") for _, r in df_other.iterrows()]
    v_calm = list(df_other["vmax_calm_m_s"].values)
    v_wind = list(df_other["vmax_crosswind_m_s"].values)

    # Append Tier 1 simulated Method 13 Config P (R1), Config H (R1), and Config H Optical (R2)
    r1_p_c = float(all_rows["R1_Config_P_13B_W0_Abort_Case_2"]["v_max_m_s"])
    r1_p_w = float(all_rows["R1_Config_P_13B_W8_Abort_Case_2"]["v_max_m_s"])
    r1_h_c = float(all_rows["R1_Config_H_13B_W0_Abort_Case_2"]["v_max_m_s"])
    r1_h_w = float(all_rows["R1_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    r2_h_c = float(all_rows["R2_Optical_Config_H_13B_W0_Abort_Case_1"]["v_max_m_s"])
    r2_h_w = float(all_rows["R2_Optical_Config_H_13B_W8_Abort_Case_1"]["v_max_m_s"])

    labels += [
        "M13 (Tier 1 Sim): Config P + 13B (R1)",
        "M13 (Tier 1 Sim): Config H + 13B (R1)",
        "M13 (Tier 1 Sim): Config H Optical (R2)",
    ]
    v_calm += [r1_p_c, r1_h_c, r2_h_c]
    v_wind += [r1_p_w, r1_h_w, r2_h_w]

    y = np.arange(len(labels))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.1, 3.95))
    ax.barh(y + h / 2, v_calm, height=h, color=OKABE_ITO["blue"], label="Calm Air (0 m/s)")
    ax.barh(y - h / 2, v_wind, height=h, color=OKABE_ITO["vermilion"], label="8 m/s Steady Crosswind")

    # Highlight Tier 1 simulated region
    ax.axhspan(len(df_other) - 0.5, len(labels) - 0.5, color=OKABE_ITO["green"], alpha=0.10)
    ax.axhline(len(df_other) - 0.5, color=OKABE_ITO["green"], ls="--", lw=1.0)
    ax.axvline(71.5, color=OKABE_ITO["purple"], ls=":", lw=1.1, label="160 mph (71.5 m/s) Corridor Target")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlabel(r"Maximum Safe Operating Velocity $V_{\max}$ (m/s)")
    ax.set_title("Design-Space Down-Selection: Analytical Bounds (Methods 1–12, 14) vs. Tier 1 Method 13", fontweight="bold")
    ax.set_xlim(0, 90)
    ax.grid(axis="x")
    ax.legend(loc="lower right", framealpha=0.95)
    _save_fig(fig, fig_dir, "fig2_trade_space_comparison")


def make_fig3_regime1_matrix(fig_dir: Path, all_rows: Dict[str, Dict[str, Any]]) -> None:
    """Figure 3: Regime 1 V_max matrix across Config P/H, 13A/13B, wind, and Abort Cases 1-3 with Wilson CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), sharey=True)
    abort_cases = ["Abort_Case_1", "Abort_Case_2", "Abort_Case_3"]
    abort_labels = ["Abort Case 1\n(Sym 8.5, 50 ms)", "Abort Case 2\n(Asym 7.2/8.5)", "Abort Case 3\n(Uncom. Fault)"]
    combos = [
        ("13A", 0.0, "13A Calm", OKABE_ITO["sky"], ""),
        ("13A", 8.0, "13A 8 m/s Wind", OKABE_ITO["orange"], "//"),
        ("13B", 0.0, "13B Calm", OKABE_ITO["blue"], ""),
        ("13B", 8.0, "13B 8 m/s Wind", OKABE_ITO["green"], "//"),
    ]
    x = np.arange(len(abort_cases))
    w = 0.19

    for ax, ch, title in zip(axes, ["Config_P", "Config_H"], ["(a) Config P (Production Autonomous EV)", "(b) Config H (Purpose-Built Transfer Chassis)"]):
        for idx, (br, wind, lbl, col, hatch) in enumerate(combos):
            vals = []
            ci_txt = []
            for ab in abort_cases:
                r = all_rows[f"R1_{ch}_{br}_W{int(wind)}_{ab}"]
                vals.append(float(r["v_max_m_s"]))
                ci_txt.append(f"[{r['wilson_ci95_lo']:.3f}]")
            xpos = x + (idx - 1.5) * w
            bars = ax.bar(xpos, vals, width=w, color=col, edgecolor="black", lw=0.6, hatch=hatch, label=lbl)
            for b, v in zip(bars, vals):
                if v > 0:
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4)
        ax.axhline(50.0, color=OKABE_ITO["vermilion"], ls="--", lw=1.0, label="H2 Exact Cliff (50.0 m/s)")
        ax.set_xticks(x)
        ax.set_xticklabels(abort_labels)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, 88)
        ax.grid(axis="y")

    axes[0].set_ylabel(r"Confirmed $V_{\max}$ (m/s, $N=1{,}000$, Wilson 95% CI $\geq 0.990$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05), frameon=True, fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, fig_dir, "fig3_regime1_vmax_matrix")


def make_fig4_three_regime_ladder(fig_dir: Path, all_rows: Dict[str, Dict[str, Any]]) -> None:
    """Figure 4: Full Three-Regime Operational Envelope Ladder (3B -> 3A -> R1 -> R2 160 mph Optical)."""
    regimes = [
        ("Regime 3B\nClass C Rough\n" + r"(IRI 8.6, $\mu=0.70$)", "Regime_3B_Optical_Config_H_13B_W8"),
        ("Regime 3A\nClass B MSR\n" + r"(IRI 4.3, $\mu=0.70$)", "Regime_3A_Optical_Config_H_13B_W8"),
        ("Regime 1\nClass A RF V2V\n(IRI 1.0, 50 ms)", "R1_Config_H_13B_W8"),
        ("Regime 2\nClass A Optical\n(IRI 1.0, 15 ms)", "R2_Optical_Config_H_13B_W8"),
    ]
    abort_specs = [
        ("Abort_Case_1", "Abort Case 1 (Symmetric Braking)", OKABE_ITO["blue"]),
        ("Abort_Case_2", "Abort Case 2 (Asymmetric Lead Cap)", OKABE_ITO["green"]),
        ("Abort_Case_3", "Abort Case 3 (Uncommanded Lead Fault)", OKABE_ITO["vermilion"]),
    ]

    x = np.arange(len(regimes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.1, 3.2))
    for i, (ab, lbl, col) in enumerate(abort_specs):
        vals = [float(all_rows[f"{pref}_{ab}"]["v_max_m_s"]) for _, pref in regimes]
        lims = [all_rows[f"{pref}_{ab}"]["first_limiting_mode"] for _, pref in regimes]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, edgecolor="black", lw=0.65, label=lbl)
        for b, v, lm in zip(bars, vals, lims):
            txt = f"{v:.1f}*" if lm == "upper_sweep_bound" else f"{v:.1f}"
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, txt, ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax.axhline(71.5, color=OKABE_ITO["purple"], ls="--", lw=1.2, label="160 mph (71.5 m/s) Intact Corridor Target")
    ax.axhline(50.0, color=OKABE_ITO["orange"], ls=":", lw=1.1, label="RF 50 ms Determ. Cliff (50.0 m/s) / R3 Cap*")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regimes])
    ax.set_ylabel(r"Confirmed $V_{\max}$ (m/s, Config H + 13B, 8 m/s Wind)")
    ax.set_title("Unified Three-Regime Operational Ladder (*Right-Censored at 50.0 m/s Regime 3 Upper Sweep Bound)", fontweight="bold", fontsize=8.4)
    ax.set_ylim(0, 104)
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=2, framealpha=0.95, fontsize=6.8)
    _save_fig(fig, fig_dir, "fig4_three_regime_ladder")


def make_fig5_failure_phase_curves(repo_root: Path, fig_dir: Path) -> None:
    """Figure 5: Speed-vs-failure-probability phase curves disaggregated by first limiting failure mode."""
    phase_path = repo_root / "phase1_tier1_multibody" / "results" / "failure_mode_phase_curves.json"
    with open(phase_path, "r", encoding="utf-8") as f:
        pdata = json.load(f)

    panels = [
        ("R1_ConfigP_13B_W8_Abort2", "(a) Config P + 13B, 8 m/s Wind, Abort Case 2"),
        ("R1_ConfigH_13B_W8_Abort2", "(b) Config H + 13B, 8 m/s Wind, Abort Case 2"),
        ("R1_ConfigH_13A_W8_Abort2", "(c) Config H + 13A (Dry Bushings), 8 m/s Wind, Abort 2"),
        ("R1_ConfigH_13B_W0_Abort1", "(d) Config H + 13B, Calm, Abort Case 1 (50 ms RF Lag)"),
    ]
    modes = [
        ("collision", "Collision Abort", OKABE_ITO["vermilion"]),
        ("binding_shock", "Binding / Collar Shock", OKABE_ITO["orange"]),
        ("aero_lift", "Front-Axle Aero Lift", OKABE_ITO["purple"]),
        ("tire_dlc_slip", "Tire DLC / Slip", OKABE_ITO["blue"]),
        ("lane_yaw", "Lane / Yaw Excursion", OKABE_ITO["sky"]),
        ("nvh_upper", "Cabin ISO 2631-1 NVH", OKABE_ITO["yellow"]),
        ("tire_speed", "Tire Speed Rating", OKABE_ITO["gray"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.4), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, panels):
        rows = pdata[key]
        speeds = np.array([r["speed_m_s"] for r in rows])
        bottom = np.zeros_like(speeds)
        for m_key, m_lbl, m_col in modes:
            vals = np.array([float(r.get(m_key, 0.0)) for r in rows])
            ax.fill_between(speeds, bottom, bottom + vals, color=m_col, alpha=0.82, label=m_lbl, step="mid")
            bottom = bottom + vals
        ax.plot(speeds, bottom, color="black", lw=1.1, label="Total Failure Prob." if key == panels[0][0] else None)
        ax.axhline(0.005, color="black", ls=":", lw=0.9)
        ax.set_title(title, fontweight="bold", fontsize=8.3)
        ax.set_xlim(15, 85)
        ax.set_ylim(0.0, 1.04)
        ax.grid(True)

    axes[1, 0].set_xlabel("Highway Operating Speed $V$ (m/s)")
    axes[1, 1].set_xlabel("Highway Operating Speed $V$ (m/s)")
    axes[0, 0].set_ylabel("First-Limiter Failure Probability")
    axes[1, 0].set_ylabel("First-Limiter Failure Probability")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.03), fontsize=7.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, fig_dir, "fig5_failure_mode_phase_curves")


def make_fig6_sobol_tornado(repo_root: Path, fig_dir: Path) -> None:
    """Figure 6: Saltelli Sobol S1 and ST tornado charts with 95% bootstrap CIs."""
    sobol_path = repo_root / "phase1_tier1_multibody" / "results" / "sobol_sensitivity_results.json"
    with open(sobol_path, "r", encoding="utf-8") as f:
        sdata = json.load(f)

    pretty = {
        "Gd_n0_m3": r"Road PSD $G_d(n_0)$",
        "m_parcel_kg": r"Payload Mass $m_p$",
        "wind_speed_m_s": r"Crosswind Speed $V_w$",
        "wind_yaw_deg": r"Wind Yaw Angle $\psi_w$",
        "v2v_brake_lag_s": r"V2V + Brake Lag $\Delta\tau$",
        "rtk_lat_rms_m": r"RTK Lateral Noise $\sigma_y$",
        "rtk_lon_rms_m": r"RTK Long. Noise $\sigma_x$",
        "mu_bearing": r"Roller Friction $\mu_b$",
        "p_launch_pa": r"Launch Pressure $P_0$",
        "bumper_gap_m": r"Bumper Gap $g_0$",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), sharex=True)
    for ax, ch, title_pfx in zip(axes, ["Config_P", "Config_H"], ["(a) Config P + 13B", "(b) Config H + 13B"]):
        m = sdata[ch]["metrics"]["composite_utilization"]
        v_ev = sdata[ch]["v_eval_m_s"]
        names = [pretty.get(n, n) for n in m["names"]]
        s1 = np.clip(np.array(m["S1"], dtype=float), 0.0, 1.0)
        s1_ci = np.abs(np.array(m["S1_conf95"], dtype=float))
        st = np.clip(np.array(m["ST"], dtype=float), 0.0, 1.0)
        st_ci = np.abs(np.array(m["ST_conf95"], dtype=float))

        order = np.argsort(st)
        y = np.arange(len(names))
        h = 0.36
        st_err = [np.minimum(st[order], st_ci[order]), np.minimum(1.0 - st[order], st_ci[order])]
        s1_err = [np.minimum(s1[order], s1_ci[order]), np.minimum(1.0 - s1[order], s1_ci[order])]
        ax.barh(y + h / 2, st[order], xerr=st_err, height=h, color=OKABE_ITO["blue"],
                ecolor="black", capsize=2.0, error_kw={"lw": 0.7}, label=r"Total-Order $S_T$ (95% CI)")
        ax.barh(y - h / 2, s1[order], xerr=s1_err, height=h, color=OKABE_ITO["orange"],
                ecolor="black", capsize=2.0, error_kw={"lw": 0.7}, label=r"First-Order $S_1$ (95% CI)")
        ax.set_yticks(y)
        ax.set_yticklabels([names[i] for i in order])
        ax.set_xlabel("Sobol Sensitivity Index")
        ax.set_title(f"{title_pfx} @ $0.95 V_{{\\max}} = {v_ev:.2f}$ m/s", fontweight="bold")
        ax.grid(axis="x")
        ax.set_xlim(0.0, 0.65)

    axes[1].legend(loc="lower right", framealpha=0.95)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig6_sobol_tornado")


def make_fig7_diagnostic_traces(repo_root: Path, fig_dir: Path) -> None:
    """Figure 7: 100 Hz diagnostic failure-onset traces at V_max vs V_max + 2.5 m/s."""
    traces_dir = repo_root / "phase1_tier1_multibody" / "results" / "traces_100hz"
    # Prefer Config H + 13A (dramatic binding onset) or Config P + 13B (lift/lane onset)
    candidates = [
        traces_dir / "R1_Config_H_13A_W8_Abort_Case_2_100hz.json",
        traces_dir / "R1_Config_P_13B_W8_Abort_Case_2_100hz.json",
        traces_dir / "R1_Config_H_13B_W8_Abort_Case_2_100hz.json",
    ]
    chosen = next((p for p in candidates if p.exists()), None)
    if chosen is None:
        raise FileNotFoundError(f"No 100 Hz diagnostic trace found in {traces_dir}")

    with open(chosen, "r", encoding="utf-8") as f:
        tb = json.load(f)

    tr_ok = tb["trace_at_vmax"]
    tr_ov = tb["trace_at_vmax_plus_2p5"]
    t_ok = np.array(tr_ok["t_s"])
    t_ov = np.array(tr_ov["t_s"])
    v_ok = tb["v_max_m_s"]
    v_ov = tb["v_over_m_s"]

    fig, axes = plt.subplots(5, 1, figsize=(7.1, 4.4), sharex=True)
    series = [
        ("bumper_gap_m", "Bumper Gap\n(m)", None),
        ("binding_force_N", "Bearing Binding\nForce (N)", None),
        ("sabot_accel_g", "Sabot Accel.\n(g)", 50.0),
        ("cabin_aw_foll_m_s2", "ISO 2631-1\n" + r"Cabin $a_w$ (m/s$^2$)", 0.63),
        ("tire_dlc_inst_front", "Front Tire\n" + r"$|\Delta F_z|/F_{z,0}$", 0.30),
    ]
    for ax, (key, ylabel, thresh) in zip(axes, series):
        ax.plot(t_ok, tr_ok[key], color=OKABE_ITO["blue"], lw=1.1, label=f"$V_{{\\max}} = {v_ok:.1f}$ m/s (Compliant)")
        ax.plot(t_ov, tr_ov[key], color=OKABE_ITO["vermilion"], lw=1.0, ls="--", label=f"$V_{{\\max}} + 2.5 = {v_ov:.1f}$ m/s (Onset)")
        if thresh is not None:
            ax.axhline(thresh, color=OKABE_ITO["gray"], ls=":", lw=0.9)
        ax.set_ylabel(ylabel, fontsize=7.4)
        ax.grid(True)

    axes[0].set_title(
        "100 Hz Diagnostic Failure-Onset Traces (Regime 1: Config H + 13A, 8 m/s Crosswind, Abort Case 2)",
        fontweight="bold",
        fontsize=8.5,
    )
    axes[0].legend(loc="upper right", ncol=2, framealpha=0.95, fontsize=7.2)
    axes[-1].set_xlabel(r"Simulation Time $t$ (s) [Sabot Launch @ 1.50 s, 50% Mid-Tube Abort @ $\approx 1.69$ s]")
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig7_diagnostic_traces_100hz")


def generate_all_figures(repo_root: Path, configs: Dict[str, Any]) -> Dict[str, Any]:
    _configure_ieee_style()
    fig_dir = repo_root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(repo_root / "phase1_tier1_multibody" / "results" / "vmax_envelope_all_regimes.json", "r", encoding="utf-8") as f:
        all_rows = {r["scenario_id"]: r for r in json.load(f)}

    make_fig1_schematic(fig_dir)
    make_fig2_trade_space(repo_root, fig_dir, all_rows)
    make_fig3_regime1_matrix(fig_dir, all_rows)
    make_fig4_three_regime_ladder(fig_dir, all_rows)
    make_fig5_failure_phase_curves(repo_root, fig_dir)
    make_fig6_sobol_tornado(repo_root, fig_dir)
    make_fig7_diagnostic_traces(repo_root, fig_dir)

    pdf_files = sorted([p.name for p in fig_dir.glob("*.pdf")])
    print(f"\n[FIGURES] Generated {len(pdf_files)} 300-DPI vector PDF & PNG figures in {fig_dir}.")
    return {"n_figures": len(pdf_files), "figure_files": pdf_files}
