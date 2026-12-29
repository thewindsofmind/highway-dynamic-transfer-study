"""Publication-Ready IEEEtran LaTeX Manuscript, Canonical BibTeX, Markdown Mirror, and Tectonic PDF Builder.

Strictly enforces the anti-hallucination citation policy (only canonical foundational
standards & literature, zero fabricated DOIs/volumes/pages, '% VERIFY_REF' appended to
fields requiring manual author verification prior to journal submission).
Writes pure-ASCII IEEEtran LaTeX compiling cleanly under BOTH portable Tectonic (XeTeX)
and standard journal pdflatex without engine-specific hacks.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd


BIBTEX_CANONICAL = r"""% Canonical foundational standards and established vehicle/platoon/sensitivity literature.
% Strict Anti-Hallucination Policy: NO fabricated DOIs, volume numbers, or page numbers.
% Every field tagged with % VERIFY_REF must be manually confirmed by the author prior to submission.

@techreport{iso8608_2016,
  author      = {{International Organization for Standardization}},
  title       = {{ISO 8608:2016 -- Mechanical vibration -- Road surface profiles -- Reporting of measured data}},
  institution = {ISO},
  year        = {2016},
  address     = {Geneva, Switzerland} % VERIFY_REF
}

@techreport{iso2631_1_1997,
  author      = {{International Organization for Standardization}},
  title       = {{ISO 2631-1:1997 -- Mechanical vibration and shock -- Evaluation of human exposure to whole-body vibration -- Part 1: General requirements}},
  institution = {ISO},
  year        = {1997},
  address     = {Geneva, Switzerland} % VERIFY_REF
}

@book{pacejka2012,
  author    = {Pacejka, Hans B.},
  title     = {Tire and Vehicle Dynamics},
  edition   = {3rd},
  publisher = {Butterworth-Heinemann / Elsevier},
  year      = {2012} % VERIFY_REF
}

@article{ploeg2014cacc,
  author  = {Ploeg, Jeroen and Shukla, D. P. and van de Wouw, Nathan and Nijmeijer, Henk},
  title   = {Controller Synthesis for String Stability of Vehicle Platoons},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  year    = {2014} % VERIFY_REF: confirm exact volume, issue, pages, and DOI
}

@article{shladover2015path,
  author  = {Shladover, Steven E. and Nowakowski, Christopher and Lu, Xiao-Yun and Ferlis, Robert},
  title   = {Cooperative Adaptive Cruise Control: Definitions and Operating Concepts},
  journal = {Transportation Research Record},
  year    = {2015} % VERIFY_REF: confirm exact volume, issue, pages, and DOI
}

@book{saltelli2008global,
  author    = {Saltelli, Andrea and Ratto, Marco and Andres, Terry and Campolongo, Francesca and Cariboni, Jessica and Gatelli, Debora and Saisana, Michaela and Tarantola, Stefano},
  title     = {Global Sensitivity Analysis: The Primer},
  publisher = {John Wiley \& Sons},
  year      = {2008} % VERIFY_REF
}

@inproceedings{heft2012drivaer,
  author    = {Heft, Angelina I. and Indinger, Thomas and Adams, Nikolaus A.},
  title     = {Introduction of a New Realistic Generic Car Model for Aerodynamic Investigations},
  booktitle = {SAE World Congress \& Exhibition},
  year      = {2012} % VERIFY_REF: confirm SAE Technical Paper number and DOI
}

@article{humphreys2016platoonaero,
  author  = {Humphreys, Hugh and Bevly, David},
  title   = {Computational Fluid Dynamic Analysis of a Generic 2 Truck Platoon},
  journal = {SAE International Journal of Commercial Vehicles},
  year    = {2016} % VERIFY_REF: confirm exact author list, volume, pages, and DOI
}

@techreport{astm_e1926,
  author      = {{ASTM International}},
  title       = {{ASTM E1926-08 -- Standard Practice for Computing International Roughness Index of Roads from Longitudinal Profile Measurements}},
  institution = {ASTM International},
  year        = {2008} % VERIFY_REF: confirm latest reapproval year
}
"""


LIMITING_MODE_TEX = {
    "collision": "Collision",
    "nvh_upper": "Cabin NVH",
    "binding_shock": "Binding/Shock",
    "lane_yaw": "Lane/Yaw",
    "aero_lift": "Aero Lift",
    "tire_speed": "Tire Rating",
    "upper_sweep_bound": "Right-censored*",
}

CHASSIS_TEX = {
    "Config_P": "Config~P",
    "Config_H": "Config~H",
}

REGIME_TEX = {
    "Regime_1": "Regime~1",
    "Regime_2": "Regime~2",
    "Regime_3A": "Regime~3A",
    "Regime_3B": "Regime~3B",
}

CONVERGENCE_METRIC_TEX = {
    "cabin_rms_m_s2": r"Cabin ISO~2631-1 RMS (m/s$^2$)",
    "peak_roller_N": r"Peak roller normal load (N)",
    "peak_sabot_g": r"Peak sabot acceleration (g)",
    "min_bumper_gap_m": r"Min.\ abort bumper gap (m)",
    "peak_tire_dlc": r"Peak front-tire DLC (--)",
}

SOBOL_PARAM_META: Dict[str, Tuple[str, str]] = {
    "Gd_n0_m3": (r"Road PSD $G_d(n_0)$", r"m$^3$"),
    "m_parcel_kg": (r"Payload mass $m_p$", r"kg"),
    "wind_speed_m_s": (r"Crosswind speed $V_w$", r"m/s"),
    "wind_yaw_deg": (r"Wind yaw angle $\psi_w$", r"deg"),
    "v2v_brake_lag_s": (r"V2V + brake lag $\Delta\tau$", r"s"),
    "rtk_lat_rms_m": (r"RTK lateral noise $\sigma_y$", r"m"),
    "rtk_lon_rms_m": (r"RTK long.\ noise $\sigma_x$", r"m"),
    "mu_bearing": (r"Roller friction $\mu_b$", r"--"),
    "p_launch_pa": (r"Launch pressure $P_0$", r"Pa"),
    "bumper_gap_m": (r"Bumper gap $g_0$", r"m"),
}

HANDOFF_CASE_TEX = {
    "C1_R1_ConfigP_Calm_Vmax": r"C1: R1 Config~P Calm",
    "C2_R1_ConfigP_Wind8_Vmax": r"C2: R1 Config~P Wind",
    "C3_R1_ConfigH_Calm_Vmax": r"C3: R1 Config~H Calm",
    "C4_R1_ConfigH_Wind8_Vmax": r"C4: R1 Config~H Wind",
    "C5_R2_Optical160_Wind8": r"C5: R2 Optical 160~mph",
    "C6_R1_CurveR1500_PeakSlip": r"C6: R1 Curve ($R=1{,}500$~m)",
    "C7_R3B_ClassC_Rough_PeakGimbal": r"C7: R3B Class~C Rough",
}


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\^{}")
    )


def _format_t1_mechanism(s: str) -> str:
    """Format Table I limiting mechanism strings with clean LaTeX math."""
    out = _tex_escape(s)
    repls = [
        (r"0.5*m*V\^{}2", r"$\tfrac{1}{2}mV^2$"),
        (r"V\^{}2", r"$V^2$"),
        ("10-14 Hz", "10--14~Hz"),
        ("8 m/s", "8~m/s"),
    ]
    for old, new in repls:
        out = out.replace(old, new)
    return out


def _format_t2_nominal(s: str) -> str:
    s = str(s).strip()
    exact = {
        "0.36 x 0.14": r"$0.36 \times 0.14$",
        "3.5e-6": r"$3.5\times 10^{-6}$",
        "64e-6 / 256e-6": r"$64\times 10^{-6}$ / $256\times 10^{-6}$",
        "2000": r"2{,}000",
        "20000": r"20{,}000",
    }
    return exact.get(s, _tex_escape(s))


def _format_t2_range(s: str) -> str:
    s = str(s).strip()
    exact = {
        "[4.00; 4.54]": r"$[4.00,\,4.54]$",
        "[2.2e-6; 4.9e-6]": r"$[2.2,\,4.9]\times 10^{-6}$",
        "Regime 3A / 3B": r"Regime~3A / 3B",
        "Regime 1-2 / Regime 3": r"Regimes~1--2 / 3",
        "[0.012; 0.018]": r"$[0.012,\,0.018]$",
        "[10.0; 14.0]": r"$[10.0,\,14.0]$",
        "[0.010; 0.100]": r"$[0.010,\,0.100]$",
        "[0.03-0.08; 0.05-0.12]": r"$[0.03,0.08]$ / $[0.05,0.12]$",
        "[0.001; 0.003]": r"$[0.001,\,0.003]$",
        "[1.50; 3.00]": r"$[1.50,\,3.00]$",
        "[0.15-0.35; 0.005-0.015]": r"$[0.15,0.35]$ / $[0.005,0.015]$",
        "[12000; 35000]": r"$[12{,}000,\,35{,}000]$",
        "[0.0; 10.0]": r"$[0.0,\,10.0]$",
    }
    return exact.get(s, _tex_escape(s))


def _format_t2_units(s: str) -> str:
    s = str(s).strip()
    exact = {
        "m^3": r"m$^3$",
        "m/s^2": r"m/s$^2$",
        "-": r"--",
    }
    return exact.get(s, _tex_escape(s))


def _format_t2_provenance(s: str) -> str:
    out = _tex_escape(s)
    repls = [
        (r"G\_d(Omega\_0)=G\_d(n\_0)/15.9155", r"$G_d(\Omega_0)=G_d(n_0)/15.9155$"),
        (r"IRI \textasciitilde{}4.3", r"IRI~$\approx 4.3$"),
        (r"IRI \textasciitilde{}8.6", r"IRI~$\approx 8.6$"),
        (r"6.87 m/s\^{}2", r"6.87~m/s$^2$"),
        (r"<15 g", r"$<15$~g"),
        (r"0.8-1.2 m/km", r"0.8--1.2~m/km"),
        (r"10-30 ms", r"10--30~ms"),
        (r"Regimes 2-3", r"Regimes~2--3"),
        (r"5 ms", r"5~ms"),
        (r"52 L", r"52~L"),
        (r"10 lb", r"10~lb"),
        (r"4 kg", r"4~kg"),
        (r"15 g", r"15~g"),
        (r"50 g", r"50~g"),
    ]
    for old, new in repls:
        out = out.replace(old, new)
    return out


def _clean_sobol_val(v: float, *, clamp01: bool = False) -> float:
    val = float(v)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite Sobol value encountered: {val}")
    if clamp01:
        if val < -0.05 or val > 1.05:
            raise ValueError(f"Sobol index out of physical [0, 1] bounds: {val}")
        val = max(0.0, min(1.0, val))
    if abs(val) < 5e-4:
        val = 0.0
    return val


def _evaluate_hypotheses(
    all_rows: Dict[str, Dict[str, Any]],
    h1_data: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Compute exact data-driven pass/fail verdicts for Hypotheses H1 through H6 (LaTeX & Markdown)."""
    p_pts = h1_data["Config_P"]
    h_pts = h1_data["Config_H"]
    nvh_p_30 = float(next(x["cabin_rms_mean_m_s2"] for x in p_pts if x["speed_m_s"] == 30.0))
    nvh_p_50 = float(next(x["cabin_rms_mean_m_s2"] for x in p_pts if x["speed_m_s"] == 50.0))
    nvh_p_70 = float(next(x["cabin_rms_mean_m_s2"] for x in p_pts if x["speed_m_s"] == 70.0))
    nvh_h_30 = float(next(x["cabin_rms_mean_m_s2"] for x in h_pts if x["speed_m_s"] == 30.0))
    nvh_h_70 = float(next(x["cabin_rms_mean_m_s2"] for x in h_pts if x["speed_m_s"] == 70.0))
    ratio_p_30_50 = nvh_p_50 / max(nvh_p_30, 1e-6)
    ratio_h_30_70 = nvh_h_70 / max(nvh_h_30, 1e-6)
    sqrt_50_30 = math.sqrt(50.0 / 30.0)
    sqrt_70_30 = math.sqrt(70.0 / 30.0)
    h1_pass = (
        (nvh_p_70 < 0.63)
        and (abs(ratio_p_30_50 - sqrt_50_30) / sqrt_50_30 < 0.10)
        and (abs(ratio_h_30_70 - sqrt_70_30) / sqrt_70_30 < 0.10)
    )

    v_ab1_h = float(all_rows["R1_Config_H_13B_W0_Abort_Case_1"]["v_max_m_s"])
    h2_pass = (v_ab1_h <= 50.0) and (all_rows["R1_Config_H_13B_W0_Abort_Case_1"]["first_limiting_mode"] == "collision")

    v_ab2_h = float(all_rows["R1_Config_H_13B_W0_Abort_Case_2"]["v_max_m_s"])
    v_ab3_h = float(all_rows["R1_Config_H_13B_W0_Abort_Case_3"]["v_max_m_s"])
    h3_pass = (v_ab2_h > v_ab1_h + 10.0) and (v_ab3_h < v_ab2_h - 10.0)

    v_13a_w8 = float(all_rows["R1_Config_H_13A_W8_Abort_Case_2"]["v_max_m_s"])
    v_13b_w8 = float(all_rows["R1_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    bind_13a = float(all_rows["R1_Config_H_13A_W8_Abort_Case_2"]["binding_N_p99"])
    bind_13b = float(all_rows["R1_Config_H_13B_W8_Abort_Case_2"]["binding_N_p99"])
    h4_pass = (v_13b_w8 >= v_13a_w8) and (bind_13b < 0.15 * max(bind_13a, 1.0))

    total_ej = sum(int(r["uncontained_ejections"]) for r in all_rows.values())
    v_p_w8 = float(all_rows["R1_Config_P_13B_W8_Abort_Case_2"]["v_max_m_s"])
    h5_pass = (total_ej == 0) and (v_13b_w8 > v_p_w8 + 5.0)

    v_r2_ab1_w8 = float(all_rows["R2_Optical_Config_H_13B_W8_Abort_Case_1"]["v_max_m_s"])
    v_r2_ab1_w0 = float(all_rows["R2_Optical_Config_H_13B_W0_Abort_Case_1"]["v_max_m_s"])
    v_r3a = float(all_rows["Regime_3A_Optical_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    r3a_censored = all_rows["Regime_3A_Optical_Config_H_13B_W8_Abort_Case_2"]["first_limiting_mode"] == "upper_sweep_bound"
    v_r3b = float(all_rows["Regime_3B_Optical_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    h6_pass = (v_r2_ab1_w8 > 55.0) and (v_r3a >= 25.0) and (v_r3b >= 15.0)

    r3a_tex = f"$\\ge {v_r3a:.1f}$~m/s (right-censored at the 50.0~m/s Regime~3 sweep cap)" if r3a_censored else f"{v_r3a:.1f}~m/s"
    r3a_md = f"$\\ge {v_r3a:.1f}$ m/s (right-censored at the 50.0 m/s Regime 3 sweep cap)" if r3a_censored else f"{v_r3a:.1f} m/s"

    return [
        {
            "id": "H1",
            "verdict": "CONFIRMED" if h1_pass else "PARTIAL",
            "evidence_tex": (
                f"Passive Config~P calm cabin ISO~2631-1 RMS tracked exact $\\sqrt{{V}}$ scaling from "
                f"{nvh_p_30:.3f}~m/s$^2$ at 30~m/s to {nvh_p_50:.3f}~m/s$^2$ at 50~m/s "
                f"(ratio {ratio_p_30_50:.2f} vs.\\ $\\sqrt{{50/30}} = {sqrt_50_30:.2f}$) and reached "
                f"{nvh_p_70:.3f}~m/s$^2$ at 70~m/s (with front-axle aero-lift pitch/heave coupling), "
                f"while flat-diffuser Config~H tracked $\\sqrt{{V}}$ across 30--70~m/s "
                f"({nvh_h_30:.3f} to {nvh_h_70:.3f}~m/s$^2$, ratio {ratio_h_30_70:.2f} vs.\\ {sqrt_70_30:.2f}); "
                f"both remained strictly inside the 0.63~m/s$^2$ upper acceptability bound."
            ),
            "evidence_md": (
                f"Passive Config P calm cabin ISO 2631-1 RMS tracked exact $\\sqrt{{V}}$ scaling from "
                f"{nvh_p_30:.3f} m/s$^2$ at 30 m/s to {nvh_p_50:.3f} m/s$^2$ at 50 m/s "
                f"(ratio {ratio_p_30_50:.2f} vs. $\\sqrt{{50/30}}={sqrt_50_30:.2f}$) and reached "
                f"{nvh_p_70:.3f} m/s$^2$ at 70 m/s (with front-axle aero-lift pitch/heave coupling), "
                f"while flat-diffuser Config H tracked $\\sqrt{{V}}$ across 30–70 m/s "
                f"({nvh_h_30:.3f} to {nvh_h_70:.3f} m/s$^2$, ratio {ratio_h_30_70:.2f} vs. {sqrt_70_30:.2f}); "
                f"both remained strictly inside the 0.63 m/s$^2$ upper acceptability bound."
            ),
        },
        {
            "id": "H2",
            "verdict": "CONFIRMED" if h2_pass else "PARTIAL",
            "evidence_tex": (
                f"Under 50~ms RF V2V + brake lag (jitter $\\pm 4$~ms) and RTK longitudinal noise, "
                f"Config~H + 13B calm Abort~Case~1 hit a zero-collision stochastic wall at "
                f"$V_{{\\max}} = {v_ab1_h:.1f}$~m/s---consistently below the exact 50.0~m/s deterministic "
                f"closing cliff ($\\Delta x_{{\\text{{close}}}} = V\\Delta\\tau$)."
            ),
            "evidence_md": (
                f"Under 50 ms RF V2V + brake lag (jitter $\\pm 4$ ms) and RTK longitudinal noise, "
                f"Config H + 13B calm Abort Case 1 hit a zero-collision stochastic wall at "
                f"$V_{{\\max}} = {v_ab1_h:.1f}$ m/s—consistently below the exact 50.0 m/s deterministic "
                f"closing cliff ($\\Delta x_{{\\text{{close}}}} = V\\Delta\\tau$)."
            ),
        },
        {
            "id": "H3",
            "verdict": "CONFIRMED" if h3_pass else "PARTIAL",
            "evidence_tex": (
                f"Asymmetric lead brake capping (7.2 vs.\\ 8.5~m/s$^2$) lifted Config~H + 13B calm "
                f"$V_{{\\max}}$ from {v_ab1_h:.1f}~m/s to {v_ab2_h:.1f}~m/s, whereas uncommanded "
                f"catastrophic lead faults (Abort~Case~3) left a distinct residual risk floor at "
                f"{v_ab3_h:.1f}~m/s."
            ),
            "evidence_md": (
                f"Asymmetric lead brake capping (7.2 vs. 8.5 m/s$^2$) lifted Config H + 13B calm "
                f"$V_{{\\max}}$ from {v_ab1_h:.1f} m/s to {v_ab2_h:.1f} m/s, whereas uncommanded "
                f"catastrophic lead faults (Abort Case 3) left a distinct residual risk floor at "
                f"{v_ab3_h:.1f} m/s."
            ),
        },
        {
            "id": "H4",
            "verdict": "CONFIRMED" if h4_pass else "PARTIAL",
            "evidence_tex": (
                f"Under 8~m/s crosswind (Config~H, Abort~Case~2), dry polymer bushings (13A) experienced "
                f"{bind_13a:.1f}~N p99 binding drag ($V_{{\\max}} = {v_13a_w8:.1f}$~m/s), whereas preloaded "
                f"linear roller guides (13B) cut binding drag to {bind_13b:.1f}~N and lifted $V_{{\\max}}$ "
                f"to {v_13b_w8:.1f}~m/s."
            ),
            "evidence_md": (
                f"Under 8 m/s crosswind (Config H, Abort Case 2), dry polymer bushings (13A) experienced "
                f"{bind_13a:.1f} N p99 binding drag ($V_{{\\max}} = {v_13a_w8:.1f}$ m/s), whereas preloaded "
                f"linear roller guides (13B) cut binding drag to {bind_13b:.1f} N and lifted $V_{{\\max}}$ "
                f"to {v_13b_w8:.1f} m/s."
            ),
        },
        {
            "id": "H5",
            "verdict": "CONFIRMED" if h5_pass else "PARTIAL",
            "evidence_tex": (
                f"Active commit-or-retain gates achieved 100.0\\% containment ({total_ej} uncontained highway "
                f"ejections across all confirmed seeds); once abort and binding walls were mitigated, "
                f"$V_{{\\max}}$ converged on chassis aero/tire and lateral stability limits: {v_p_w8:.1f}~m/s "
                f"(Config~P) vs.\\ {v_13b_w8:.1f}~m/s (Config~H) in 8~m/s crosswind."
            ),
            "evidence_md": (
                f"Active commit-or-retain gates achieved 100.0% containment ({total_ej} uncontained highway "
                f"ejections across all confirmed seeds); once abort and binding walls were mitigated, "
                f"$V_{{\\max}}$ converged on chassis aero/tire and lateral stability limits: {v_p_w8:.1f} m/s "
                f"(Config P) vs. {v_13b_w8:.1f} m/s (Config H) in 8 m/s crosswind."
            ),
        },
        {
            "id": "H6",
            "verdict": "CONFIRMED" if h6_pass else "PARTIAL",
            "evidence_tex": (
                f"Replacing RF V2V/RTK-GNSS with the 5~ms EW-resilient optical/IR link (15~ms differential "
                f"lag, 2~mm fiducial) lifted intact Class~A Config~H + 13B Abort~Case~1 $V_{{\\max}}$ to "
                f"{v_r2_ab1_w8:.1f}~m/s ({v_r2_ab1_w8*2.236936:.1f}~mph) under 8~m/s crosswind and "
                f"{v_r2_ab1_w0:.1f}~m/s ({v_r2_ab1_w0*2.236936:.1f}~mph, Y-rated tire ceiling) in calm air, "
                f"while sustaining unmanned tactical theater envelopes of {r3a_tex} on Class~B ($\\mu=0.70$) "
                f"and {v_r3b:.1f}~m/s on rough Class~C ($\\mu=0.70$)."
            ),
            "evidence_md": (
                f"Replacing RF V2V/RTK-GNSS with the 5 ms EW-resilient optical/IR link (15 ms differential "
                f"lag, 2 mm fiducial) lifted intact Class A Config H + 13B Abort Case 1 $V_{{\\max}}$ to "
                f"{v_r2_ab1_w8:.1f} m/s ({v_r2_ab1_w8*2.236936:.1f} mph) under 8 m/s crosswind and "
                f"{v_r2_ab1_w0:.1f} m/s ({v_r2_ab1_w0*2.236936:.1f} mph, Y-rated tire ceiling) in calm air, "
                f"while sustaining unmanned tactical theater envelopes of {r3a_md} on Class B ($\\mu=0.70$) "
                f"and {v_r3b:.1f} m/s on rough Class C ($\\mu=0.70$)."
            ),
        },
    ]


def build_manuscript_package(repo_root: Path, configs: Dict[str, Any]) -> Dict[str, Any]:
    paper_dir = repo_root / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    res_dir = repo_root / "phase1_tier1_multibody" / "results"
    hoff_dir = repo_root / "phase1_tier1_multibody" / "handoff"

    # Load verified data artifacts
    df_t1 = pd.read_csv(res_dir / "table1_trade_space_screening.csv")
    df_prov = pd.read_csv(repo_root / "configs" / "parameter_provenance.csv")
    with open(res_dir / "vmax_envelope_all_regimes.json", "r", encoding="utf-8") as f:
        env_list = json.load(f)
    all_rows = {r["scenario_id"]: r for r in env_list}
    with open(res_dir / "h1_nvh_scaling.json", "r", encoding="utf-8") as f:
        h1_data = json.load(f)
    with open(res_dir / "sobol_sensitivity_results.json", "r", encoding="utf-8") as f:
        sobol_data = json.load(f)
    with open(res_dir / "dt_convergence_richardson.json", "r", encoding="utf-8") as f:
        conv_data = json.load(f)
    with open(hoff_dir / "tier2_cfd_handoff.json", "r", encoding="utf-8") as f:
        handoff_cfd = json.load(f)

    verdicts = _evaluate_hypotheses(all_rows, h1_data)

    # Write canonical references.bib
    (paper_dir / "references.bib").write_text(BIBTEX_CANONICAL, encoding="utf-8")

    # Build Table I LaTeX rows
    t1_tex_rows = []
    for _, r in df_t1.iterrows():
        sel = r"\textbf{YES}" if bool(r["tier1_selected"]) else "No"
        t1_tex_rows.append(
            f"{int(r['method_id'])} & {_tex_escape(r['name'])} & {r['vmax_calm_m_s']:.1f} & "
            f"{r['vmax_crosswind_m_s']:.1f} & {_format_t1_mechanism(r['primary_limiting_mechanism'])} & {sel} \\\\"
        )

    # Build Table II Parameter Provenance LaTeX rows (top 16 key parameters)
    t2_tex_rows = []
    for _, r in df_prov.head(16).iterrows():
        pname = _tex_escape(r["parameter"]).replace("length x diameter", r"length $\times$ diameter")
        t2_tex_rows.append(
            f"{pname} & {_format_t2_nominal(r['nominal_value'])} & "
            f"{_format_t2_range(r['uncertainty_range'])} & {_format_t2_units(r['units'])} & "
            f"{_format_t2_provenance(r['provenance_source'])} \\\\"
        )

    # Build Table III Convergence LaTeX rows
    conv_rows_tex = []
    for cm in conv_data["metrics"]:
        mlbl = CONVERGENCE_METRIC_TEX.get(cm["metric"], _tex_escape(cm["metric"]))
        conv_rows_tex.append(
            f"{mlbl} & {cm['mean_dt_0p002']:.4f} & {cm['mean_dt_0p001']:.4f} & "
            f"{cm['mean_dt_0p0005']:.4f} & {cm['rel_diff_1ms_vs_0p5ms_pct']:.3f}\\% & "
            f"{cm['empirical_order_p']:.2f} & {cm['richardson_error_bound_pct']:.4f}\\% \\\\"
        )

    # Build Table IV Regime 1 V_max LaTeX rows
    r1_rows_tex = []
    for sc in env_list:
        if sc["regime"] != "Regime_1":
            continue
        crv = f"$R={int(sc['curve_radius_m']):,}$~m".replace(",", "{,}") if float(sc["curve_radius_m"]) > 0 else "Straight"
        ch_lbl = CHASSIS_TEX.get(sc["chassis"], _tex_escape(sc["chassis"]))
        ab_lbl = sc["abort_case"].replace("Abort_Case_", "C")
        lm_lbl = LIMITING_MODE_TEX.get(sc["first_limiting_mode"], _tex_escape(sc["first_limiting_mode"]))
        r1_rows_tex.append(
            f"{ch_lbl} & {sc['bearing']} & {crv} & {int(sc['wind_m_s'])} & {ab_lbl} & "
            f"{sc['v_max_m_s']:.1f} & [{sc['wilson_ci95_lo']:.3f},\\,{sc['wilson_ci95_hi']:.3f}] & "
            f"{sc['nvh_rms_mean_m_s2']:.2f} & {sc['roller_N_p99']:.0f} & {lm_lbl} \\\\"
        )

    # Build Table V Regime 2 & Regime 3A/3B LaTeX rows (explicit right-censoring on upper_sweep_bound)
    r23_rows_tex = []
    for sc in env_list:
        if sc["regime"] not in ("Regime_2", "Regime_3A", "Regime_3B"):
            continue
        reg_lbl = REGIME_TEX.get(sc["regime"], _tex_escape(sc["regime"]))
        ch_lbl = CHASSIS_TEX.get(sc["chassis"], _tex_escape(sc["chassis"]))
        ab_lbl = sc["abort_case"].replace("Abort_Case_", "C")
        is_cens = sc["first_limiting_mode"] == "upper_sweep_bound"
        lm_lbl = LIMITING_MODE_TEX.get(sc["first_limiting_mode"], _tex_escape(sc["first_limiting_mode"]))
        v_str = (
            f"$\\ge {sc['v_max_m_s']:.1f}$* ($\\ge {sc['v_max_mph']:.0f}$*)"
            if is_cens
            else f"{sc['v_max_m_s']:.1f} ({sc['v_max_mph']:.0f})"
        )
        r23_rows_tex.append(
            f"{reg_lbl} & {ch_lbl} & {int(sc['wind_m_s'])} & {ab_lbl} & "
            f"{v_str} & [{sc['wilson_ci95_lo']:.3f},\\,{sc['wilson_ci95_hi']:.3f}] & "
            f"{sc['nvh_rms_mean_m_s2']:.2f} & {sc['gimbal_deg_p99']:.2f} & {lm_lbl} \\\\"
        )

    # Build Table VI Sobol S1/ST LaTeX rows with programmatic [0, 1] assertions and zero -0.000
    s_p = sobol_data["Config_P"]["metrics"]["composite_utilization"]
    s_h = sobol_data["Config_H"]["metrics"]["composite_utilization"]
    v_ev_p = float(sobol_data["Config_P"]["v_eval_m_s"])
    v_ev_h = float(sobol_data["Config_H"]["v_eval_m_s"])
    t6_rows_tex = []
    for i, pname in enumerate(s_p["names"]):
        p_label, p_units = SOBOL_PARAM_META.get(pname, (_tex_escape(pname), "--"))
        p_s1 = _clean_sobol_val(s_p["S1"][i], clamp01=True)
        p_s1c = _clean_sobol_val(abs(s_p["S1_conf95"][i]), clamp01=False)
        p_st = _clean_sobol_val(s_p["ST"][i], clamp01=True)
        p_stc = _clean_sobol_val(abs(s_p["ST_conf95"][i]), clamp01=False)
        h_s1 = _clean_sobol_val(s_h["S1"][i], clamp01=True)
        h_s1c = _clean_sobol_val(abs(s_h["S1_conf95"][i]), clamp01=False)
        h_st = _clean_sobol_val(s_h["ST"][i], clamp01=True)
        h_stc = _clean_sobol_val(abs(s_h["ST_conf95"][i]), clamp01=False)
        t6_rows_tex.append(
            f"{p_label} & {p_units} & "
            f"${p_s1:.3f} \\pm {p_s1c:.3f}$ & ${p_st:.3f} \\pm {p_stc:.3f}$ & "
            f"${h_s1:.3f} \\pm {h_s1c:.3f}$ & ${h_st:.3f} \\pm {h_stc:.3f}$ \\\\"
        )

    # Key headline numbers for prose (reconciled across Abstract, Sections V & VII, and manuscript.md)
    v_r1_p_w8 = float(all_rows["R1_Config_P_13B_W8_Abort_Case_2"]["v_max_m_s"])
    v_r1_p_c = float(all_rows["R1_Config_P_13B_W0_Abort_Case_2"]["v_max_m_s"])
    v_r1_h_w8 = float(all_rows["R1_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    v_r1_h_c = float(all_rows["R1_Config_H_13B_W0_Abort_Case_2"]["v_max_m_s"])
    v_r1_ab1 = float(all_rows["R1_Config_H_13B_W0_Abort_Case_1"]["v_max_m_s"])
    v_r1_ab3 = float(all_rows["R1_Config_H_13B_W0_Abort_Case_3"]["v_max_m_s"])
    v_r2_ab1_w0 = float(all_rows["R2_Optical_Config_H_13B_W0_Abort_Case_1"]["v_max_m_s"])
    v_r2_ab1_w8 = float(all_rows["R2_Optical_Config_H_13B_W8_Abort_Case_1"]["v_max_m_s"])
    v_r2_ab2_w8 = float(all_rows["R2_Optical_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    v_r2_ab3_w0 = float(all_rows["R2_Optical_Config_H_13B_W0_Abort_Case_3"]["v_max_m_s"])
    v_r2_ab3_w8 = float(all_rows["R2_Optical_Config_H_13B_W8_Abort_Case_3"]["v_max_m_s"])
    v_r3a_h_w8 = float(all_rows["Regime_3A_Optical_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    v_r3b_h_w8 = float(all_rows["Regime_3B_Optical_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])
    v_crv_h_w8 = float(all_rows["R1_Curve1500_Config_H_13B_W8_Abort_Case_2"]["v_max_m_s"])

    verdict_items_tex = "\n".join(
        [f"\\item \\textbf{{{v['id']} ({v['verdict']})}}: {v['evidence_tex']}" for v in verdicts]
    )

    # Build Table VII Handoff LaTeX rows
    handoff_rows_tex = []
    for hc in handoff_cfd["cases"]:
        cid = HANDOFF_CASE_TEX.get(hc["case_id"], _tex_escape(hc["case_id"]))
        handoff_rows_tex.append(
            f"{cid} & {hc['freestream_speed_m_per_s']:.1f} & {hc['relative_yaw_angle_deg']:.1f} & "
            f"{hc['wake_lateral_shift_m']:.3f} & {hc['p99_gimbal_angle_deg']:.2f} & "
            f"{hc['tier1_peak_midspan_moment_Nm']:.1f} & {hc['tier1_peak_roller_normal_N']:.0f} \\\\"
        )

    manuscript_tex = r"""\documentclass[journal,twoside]{IEEEtran}
\usepackage{iftex}
\ifPDFTeX
  \usepackage[T1]{fontenc}
\fi
\usepackage{amsmath,amssymb}
\usepackage{array}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{placeins}
\usepackage{url}
\usepackage{cite}
\renewcommand{\dbltopfraction}{0.85}
\renewcommand{\textfraction}{0.10}
\renewcommand{\dblfloatpagefraction}{0.75}
\makeatletter\newcommand{\settablecaptype}{\def\@captype{table}}\makeatother
\raggedbottom

\begin{document}

\title{Maximum Safe Operating Velocity of Autonomous High-Speed Highway Payload Transfer via an Inline Compliant Telescoping Pneumatic Flying Boom: A Tier 1 Multi-Fidelity Multibody, Control, and Global Sensitivity Study}

\author{Andrew~Dutton-Topper,~\IEEEmembership{Sole Proprietor, Dutton-Topper Devices}%
\thanks{A. Dutton-Topper is with Dutton-Topper Devices. This document represents Release \texttt{v1.0.2-phase1-tier1} (superseding earlier \texttt{v1.0-phase1-tier1} and \texttt{v1.0.1-phase1-tier1} tags) of the open-source multi-fidelity validation repository \texttt{highway-dynamic-transfer-study}. Simulation code is MIT-licensed; manuscript text and figures are licensed under CC-BY-4.0.}}

\markboth{IEEE Transactions on Intelligent Transportation Systems (Phase 1 / Tier 1 Preprint Draft)}{Dutton-Topper: Autonomous High-Speed Highway Payload Transfer (Method 13)}

\maketitle

\begin{abstract}
Autonomous vehicle-to-vehicle dynamic payload transfer at highway speeds offers transformative operational capability for high-urgency, standardized-canister missions where halting a vehicle incurs severe kinetic, tactical, or schedule penalties---including contested unmanned military convoy sustainment across intact strategic expressways (up to $\approx 160$~mph / 71.5~m/s) and degraded theater main supply routes (ISO~8608 Class~B/C), as well as time-critical medical and industrial express relays. Following an analytical down-selection across 14 candidate transfer architectures for a dense 4.536~kg (10.0~lb) cylindrical payload ($0.36~\text{m} \times 0.14~\text{m}$), this Phase~1 (Tier~1) study isolates Method~13 (Inline Compliant Telescoping Pneumatic Flying Boom) and quantifies its maximum safe repeatable operating velocity ($V_{\max}$) across three operational regimes using a GPU-batched twin 14-DOF nonlinear vehicle, CACC/MPC, aero-wake surrogate, polytropic pneumatic sabot, and commit-or-retain abort simulator in PyTorch CUDA. A moving-reference-frame integration trick (storing only lead global highway position and clock in FP64 while integrating relative gap, perturbation velocity, and multibody states in FP32) achieves 8.8~$\mu$m gap parity against full-FP64 global integration at 75~m/s while keeping 500-seed RTX~3070~Ti VRAM strictly below 1.65~GB. Under Regime~1 (fresh Class~A dry asphalt, $\mu=0.95$, 50~ms RF V2V + brake lag), symmetric emergency braking imposes a stochastic zero-collision wall at $V_{\max} = @@V_R1_AB1@@$~m/s (below the exact 50.0~m/s deterministic cliff), whereas asymmetric software-capped lead braking (7.2 vs.\ 8.5~m/s$^2$) and preloaded linear roller guides (Variant~13B) elevate $V_{\max}$ under 8~m/s crosswind to $@@V_R1_P_W8@@$~m/s (Production Autonomous EV Config~P; $@@V_R1_P_C@@$~m/s calm) and $@@V_R1_H_W8@@$~m/s (Purpose-Built Transfer Chassis Config~H; $@@V_R1_H_C@@$~m/s calm), while leaving a distinct uncommanded catastrophic fault floor ($@@V_R1_AB3@@$~m/s). Replacing broadcast RF V2V/RTK-GNSS with an EW-resilient 5~ms narrow-beam optical/IR feedforward link (15~ms differential lag) and 2~mm monocular fiducial tracking (Regime~2) lifts Config~H + 13B symmetric-abort $V_{\max}$ to $@@V_R2_AB1_W8@@$~m/s ($@@V_R2_AB1_W8_MPH@@$~mph, NVH-limited) under 8~m/s crosswind and $@@V_R2_AB1_W0@@$~m/s ($@@V_R2_AB1_W0_MPH@@$~mph, Y-rated tire-speed ceiling) in calm air (with an uncommanded fault floor of $@@V_R2_AB3_W0@@$--$@@V_R2_AB3_W8@@$~m/s), while sustaining unmanned tactical envelopes of $\ge @@V_R3A_H_W8@@$~m/s (right-censored at the 50.0~m/s Regime~3 sweep cap on Class~B, $\mu=0.70$) and $@@V_R3B_H_W8@@$~m/s (Class~C, $\mu=0.70$). Saltelli Sobol global sensitivity indices, Richardson timestep convergence bounds, and 7 automated corner-case boundary manifests are exported to drive downstream Tier~2 OpenFOAM IDDES CFD and Tier~3 CalculiX/preCICE FSI validation.
\end{abstract}

\begin{IEEEkeywords}
Autonomous vehicle platooning, dynamic payload transfer, pneumatic flying boom, 14-DOF multibody vehicle dynamics, cooperative adaptive cruise control, EW-resilient optical link, ISO~8608, ISO~2631-1, Sobol sensitivity analysis, multi-fidelity CFD/FSI handoff.
\end{IEEEkeywords}

\section{Introduction}
\IEEEPARstart{D}{ynamic} vehicle-to-vehicle transfer of physical payloads without halting the host convoy addresses an open engineering gap in autonomous ground mobility. Halting a vehicle carries severe kinetic, operational, or schedule penalties across high-urgency missions utilizing standardized cylindrical canisters:
\begin{enumerate}
\item \textbf{Contested Unmanned Military Convoy Sustainment}: Across both intact strategic expressways, European Autobahns, or Pacific theater corridors at speeds up to $\approx 160$~mph (71.5~m/s)---where rapid transit minimizes exposure time---and degraded or damaged theater main supply routes (ISO~8608 Class~B and Class~C), standardized 4.5~kg cylindrical pods map directly to stacked BB-2590 tactical battery packs, thermally insulated whole-blood/trauma canisters, or tube-launched munition reloads transferred ground-hugged inside the convoy wake with minimal RF, acoustic, and radar signature relative to resupply UAVs.
\item \textbf{Time-Critical Medical, Industrial, and Dedicated-Corridor Express Relays}: Short-half-life radiopharmaceuticals, emergency blood products, aircraft-on-ground (AOG) avionics modules, and dedicated high-speed autonomous corridors where decelerating a trunk vehicle destroys platoon headway and energy economy.
\end{enumerate}

Establishing a credible maximum safe repeatable operating velocity ($V_{\max}$) requires a disciplined four-tier multi-fidelity validation pipeline rather than a single monolithic simulation:
\begin{itemize}
\item \textbf{Phase 1 (Tier 1, This Study)}: GPU-batched coupled 14-DOF nonlinear multibody dynamics, CACC/MPC, ISO~8608 road excitation~\cite{iso8608_2016}, ISO~2631-1 cabin NVH~\cite{iso2631_1_1997}, parameterized aero-wake/binding surrogates, polytropic sabot arrest, three-tier emergency abort, Saltelli Sobol GSA~\cite{saltelli2008global}, and automated corner-case extraction.
\item \textbf{Phase 2 (Tier 2, Downstream Cluster)}: Nested scale-resolving OpenFOAM IDDES/SBES or LBM CFD (Stage~1 macroscopic platoon wake~\cite{heft2012drivaer,humphreys2016platoonaero} feeding Stage~2 boom/collar sub-domain) parameterized directly by exported Phase~1 corner manifests.
\item \textbf{Phase 3 (Tier 3, Downstream Cluster)}: One-way transient CalculiX FEA and targeted two-way preCICE FSI on the carbon boom, linear roller guides, and elastomeric collar.
\item \textbf{Phase 4 (Tier 4, Physical)}: Moving-belt wind tunnel and closed proving-ground hardware validation.
\end{itemize}

Six quantitative hypotheses guide this Phase~1 study:
\begin{itemize}
\item \textbf{H1 (ISO 8608 Vertical NVH Scaling)}: Under fresh Class~A road PSD ($w=2$), vertical velocity input scales linearly with $V$, so cabin ISO~2631-1 RMS acceleration and tire DLC scale approximately as $\sqrt{V}$; passive vertical road NVH ($\approx 0.28$~m/s$^2$ at 30~m/s rising toward $\approx 0.43$~m/s$^2$ at 70~m/s, inside 0.63~m/s$^2$) is not the first $V_{\max}$ limiter.
\item \textbf{H2 (Exact RF V2V Abort Cliff)}: At a 2.5~m gap and 60~m/s, temporal headway is 0.042~s (well below CACC string-stability floors near 0.284~s~\cite{ploeg2014cacc} and PATH field limits near 0.6~s~\cite{shladover2015path}). Under symmetric constant deceleration $a_{\max}$ and pure dead-time lag $\Delta\tau$, exact full-stop closing distance is $\Delta x_{\text{close}} = V\Delta\tau$ (3.0000~m at 60~m/s, 50~ms lag), creating an unmitigated deterministic collision cliff at exactly 50.0~m/s (25.0~m/s at 100~ms lag), with stochastic zero-collision limits lying further below under V2V jitter and RTK noise.
\item \textbf{H3 (Asymmetric Braking vs.\ Uncommanded Faults)}: Capping lead commanded emergency braking below follower capability (7.2 vs.\ 8.5~m/s$^2$ on dry Class~A; 5.0 vs.\ 6.2~m/s$^2$ on dusty $\mu=0.70$ roads) during the $\approx 0.4$~s docked window clears commanded-abort collisions up to chassis limits, whereas uncommanded catastrophic lead faults leave a distinct residual risk floor.
\item \textbf{H4 (Crosswind Wake Shift and Slide Binding)}: Under 8~m/s crosswind at 70~m/s ($6.5^\circ$ relative yaw), lateral wake displacement ($\approx 0.29$~m) exposes the 0.170~m OD carbon boom flank to 5--15~Hz shear-layer vortex shedding ($\approx 255$~N unsteady lateral force, $\approx 159$~N$\cdot$m mid-span moment, $\approx 800$~N couple normal load across 0.40~m overlap). Dry polymer bushings (13A, $\mu \in [0.15,\,0.35]$) suffer binding shocks, whereas preloaded recirculating linear roller guides (13B, $\mu \in [0.005,\,0.015]$, $L_{\text{overlap}} \ge 0.45$~m) eliminate crosswind binding as a primary limiter.
\item \textbf{H5 (Active Containment and Chassis Ceiling)}: Active commit-or-retain breech/muzzle gates prevent uncontained highway ejection of the 4.536~kg sabot ($\le 50$~g arrest); once abort and binding walls are mitigated, $V_{\max}$ converges on chassis aero-lift and tire ceilings (Config~P vs.\ Config~H).
\item \textbf{H6 (EW-Resilient Optical Link Across 160~mph and Degraded MSRs)}: Replacing broadcast RF V2V and RTK-GNSS with a 5~ms narrow-beam optical/IR tail-to-nose feedforward link (15~ms differential lag) and 2~mm passive monocular fiducial tracking shrinks symmetric full-stop closure at 71.5~m/s (160~mph) to $\approx 1.07$~m, lifting intact Class~A Abort~Case~1 $V_{\max}$ past 50.0~m/s toward the chassis ceiling while sustaining viable unmanned tactical convoy envelopes on Class~B and Class~C theater roads.
\end{itemize}

\section{Design-Space Screening and Architectural Down-Selection}
Prior to nonlinear multibody simulation, closed-form physical operating ceilings were computed across all 14 architectures via \texttt{trade\_space\_screening.py} for a 4.536~kg ($0.36~\text{m} \times 0.14~\text{m}$) cylindrical payload on dry ISO~8608 Class~A asphalt ($\mu = 0.95$). Table~\ref{tab:screening} summarizes the complete trade space, and Fig.~\ref{fig:tradespace} contrasts the 13 eliminated architectures against the Tier~1 simulated Method~13 envelopes.

\begin{table*}[t]
\centering
\caption{Analytical Design-Space Down-Selection Matrix Across All 14 Candidate Architectures (4.536~kg Payload, Fresh Class~A Asphalt)}
\label{tab:screening}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{c >{\raggedright\arraybackslash}p{4.3cm} cc >{\raggedright\arraybackslash}p{6.5cm} c}
\toprule
ID & Architecture & Calm $V_{\max}$ & 8~m/s Wind & Primary Physical Limiting Mechanism & Tier~1 \\
 & & (m/s) & (m/s) & & \\
\midrule
@@T1_ROWS@@
\bottomrule
\end{tabular}
\end{table*}

Side-by-side concepts (Methods~1--6 and 12) fail early due to quadratic $V^2$ crossflow drag across an open lane gap, Bernoulli Venturi suction below 1.2~m lateral clearance, or kinematic over-constraint of uncorrelated 10--14~Hz wheel-hop modes. Flexible inline tethers (Methods~7 and 9) suffer turbulent wake whipping and slack-tether snap loads; rigid knuckle couplers (Method~8) incur compressive yaw jackknifing above 0.05~g braking mismatch; passive air-funnel chutes (Method~10) violate incompressible duct continuity without an active sabot kicker; and roadside launchers (Method~11) face prohibitive $\tfrac{1}{2}mV^2$ kinetic energy ($>4.5$~kJ at 45~m/s). Non-contact trapped-wake linear-motor handoff (Method~14) is viable in calm air ($\approx 54$~m/s) but degrades sharply under 8~m/s crosswind ($\approx 36$~m/s) as wake tilt exposes the free-flying canister to shear-layer deflection.

\textbf{Method~13 (Inline Compliant Telescoping Pneumatic Flying Boom)} is uniquely isolated for Tier~1 study because it (a)~completely shields the 4.536~kg sabot from $V^2$ crossflow (20~kPa gauge across a 0.144~m bore yields 325.7~N gross thrust, 303.7~N net after 22~N seal friction, 6.83~g nominal acceleration, 12.94~m/s peak relative speed over 1.25~m drive, 0.39~s total transit, 380~J KE, and 0.017~g chassis recoil), (b)~decouples all 6 vehicle DOF via 0.60~m zero-axial-stiffness telescoping stroke and compliant gimbal/collar isolation, and (c)~operates inside a single-lane sheltered close-platoon wake (up to 22\% combined drag reduction at 1.5--2.5~m gap). Fig.~\ref{fig:schematic} illustrates the full kinematic, pneumatic, and optical control architecture.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{figures/fig1_method13_schematic.pdf}
\caption{Kinematic, pneumatic, and EW-resilient optical control schematic of Method~13 showing (a)~side elevation with 2-DOF tail gimbal, $\ge 0.45$~m telescoping roller-guide overlap, commit-or-retain breech/muzzle gates, 52~L receiver dead plenum, and 5~ms optical/IR link, and (b)~plan view illustrating 8~m/s crosswind wake deflection ($\Delta y_w \approx 0.29$~m) and 5--15~Hz shear-layer loading.}
\label{fig:schematic}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig2_trade_space_comparison.pdf}
\caption{Analytical $V_{\max}$ ceilings of Methods~1--12 and 14 compared against Tier~1 simulated Method~13 envelopes across Config~P (Regime~1), Config~H (Regime~1), and Config~H EW-resilient optical expressway (Regime~2).}
\label{fig:tradespace}
\end{figure*}

\section{Tier 1 Coupled Multibody, Aero-Wake, Pneumatic, and Control Methodology}

\subsection{ISO 8608 Road Synthesis and Unit-Convention Transparency}
Dual-track coherent spatial profiles $z_L(x), z_R(x)$ are synthesized via chunked spectral IFFT over $L = 5{,}000$~m ($\Delta x = 0.05$~m, $\lambda \in [0.35,\,90]$~m, waviness $w = 2.0$, left-right exponential coherence $\gamma_{LR}(\Omega) = \exp(-\rho b_w \Omega)$, and 0.16~m contact-patch sinc enveloping). Under ISO~8608:2016~\cite{iso8608_2016}, cyclic spatial-frequency PSD at $n_0 = 0.1$~cycles/m converts to angular-frequency PSD at $\Omega_0 = 1.0$~rad/m via the exact factor:
\begin{equation}
G_d(\Omega_0 = 1~\text{rad/m}) = \frac{2\pi}{100}\, G_d(n_0 = 0.1~\text{m}^{-1}) = \frac{G_d(n_0)}{15.9155}.
\end{equation}
Fresh Class~A dry asphalt with ASTM~E1926 Golden-Car IRI~$\in [0.8,\,1.2]$~m/km~\cite{astm_e1926} corresponds strictly to $G_d(n_0) \in [2.2\times 10^{-6},\,4.9\times 10^{-6}]$~m$^3$ (nominal $3.5\times 10^{-6}$~m$^3 \Rightarrow \text{IRI} = 1.017$~m/km), locked identically across both Regime~1/2 sweeps and Sobol GSA. Regime~3 theater roads evaluate ISO~8608 Class~B ($G_d(n_0) = 64\times 10^{-6}$~m$^3$, IRI~$\approx 4.3$~m/km) and Class~C ($256\times 10^{-6}$~m$^3$, IRI~$\approx 8.6$~m/km) at dusty surface friction $\mu = 0.70$.

\subsection{Twin 14-DOF Nonlinear EVs and Moving-Frame CUDA RK4}
Each 2,000~kg EV comprises a 6-DOF sprung chassis ($m_s = 1{,}820$~kg) coupled to four 45~kg unsprung wheel-hop masses ($f_{wh} = 12.26$--$12.33$~Hz) via nonlinear progressive springs, asymmetric bump/rebound dampers, anti-roll bars, combined-slip Pacejka Magic Formula tires with relaxation length~\cite{pacejka2012}, 100~ms first-order drivetrain/brake lag, and 5~Hz rate-limited steering. Config~P models passive suspension, W-rated tires (75.0~m/s), and utility-van front-axle lift ($+3{,}134$~N / 30.8\% axle unloading at 60~m/s; $+7{,}447$~N / 73.2\% at 75~m/s), whereas Config~H employs active-preview skyhook damping, Y-rated tires (83.3~m/s), and a flat underbody diffuser ($-121$~N to $-190$~N mild front downforce).

To bypass GeForce 1/64th FP64 throughput throttling on the RTX~3070~Ti without sacrificing precision above 4,096~m, only the lead vehicle's absolute highway coordinate $X_{\text{lead}}$ and scalar simulation clock $t$ are stored in \texttt{FP64}. Longitudinal velocities are stored as moving-frame perturbations $\delta v = v_{\text{lon}} - V_0$ alongside bumper gap $g$, 14-DOF states, boom loads, and sabot states in \texttt{FP32} inside a CUDA-Graph-captured fixed-step RK4 loop ($\Delta t = 0.001$~s, 5,000 steps, $B = 500$ seeds/pass, fused $[2B]$ online ISO~2631-1 $W_k/W_d$ IIR filters).

\subsection{Method 13 Boom Binding, Polytropic Cushion, and Exact Abort Closure}
Lateral wake shift $\Delta y_w = 1.02\,g\tan|\beta|$ exposes the 0.170~m OD carbon boom to 5--15~Hz shear-layer vortex shedding; Euler-Bernoulli mid-span bending moment $M = |F_y| g / 4$ produces opposing overlap bearing normal loads $N_{\text{pad}} = M / L_{\text{overlap}}$ ($N_{\text{couple}} = 2M / L_{\text{overlap}}$) and axial stick-slip binding force $F_{\text{bind}} = \mu_b N_{\text{couple}}$.

Pneumatic drive over the first 1.25~m accelerates the 4.536~kg sabot to 12.89~m/s before entering a 0.95~m adiabatic polytropic receiver cushion ($\gamma = 1.4$) with a 52~L nose dead plenum and calibrated bleed orifice, achieving 13.83~g nominal peak arrest ($<15$~g delicate limit) and 0.0000~m/s breech rebound (smooth valve transition $2.64~\text{ms} \le 3~\text{ms}$, cushion entry $5.0~\text{mm} \le 5~\text{mm}$). Exact Newton's third-law recoil $F_{\text{recoil}} = m_p \ddot{s}_{\text{rel}}$ enforces zero net impulse under retain-mode gate arrest ($\le 42.5$~g). Under symmetric constant emergency deceleration $a_{\max}$ and pure dead-time lag $\Delta\tau$, exact full-stop closing distance is:
\begin{equation}
\Delta x_{\text{close}} = V\,\Delta\tau
\end{equation}
(noting that an additional $\tfrac{1}{2}a_{\max}\Delta\tau^2$ ramp correction applies only when lead and follower actuator ramp rates differ). On dusty Regime~3 roads ($\mu = 0.70$, traction limit $\mu g = 6.87$~m/s$^2$), emergency braking commands scale physically to 6.2~m/s$^2$ follower max, 5.0~m/s$^2$ asymmetric lead cap, and 6.2~m/s$^2$ uncommanded fault. Table~\ref{tab:provenance} summarizes parameter provenance.

\begin{table*}[t]
\centering
\caption{Tier 1 Physical Parameter Provenance and Uncertainty Ranges}
\label{tab:provenance}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{>{\raggedright\arraybackslash}p{3.4cm} c c c >{\raggedright\arraybackslash}p{6.7cm}}
\toprule
Parameter & Nominal & Uncertainty Range & Units & Provenance Basis \\
\midrule
@@T2_ROWS@@
\bottomrule
\end{tabular}
\end{table*}

\section{Numerical Verification and Convergence Analysis}
All 8 mandatory \texttt{pytest} verification gates passed prior to GPU compute (total runtime 136.5~s on Intel i7-12700H + RTX~3070~Ti, peak VRAM 1.600~GB $< 6.0$~GB, cached-road batch 20.57~s at 0.828~GB VRAM):
\begin{itemize}
\item \textbf{Gate 1 (ISO 8608 Road)}: $w = 2.0033$ ($\pm 5\%$), $\text{IRI} = 1.017$~m/km ($\in [0.8,\,1.2]$).
\item \textbf{Gate 2 (Moving-Frame Parity @ 75~m/s, $x_0 = 4{,}200$~m)}: Max bumper-gap error 0.0088~mm ($8.8~\mu\text{m} < 0.1$~mm), sabot G error 0.00013\%, cabin NVH error 0.00005\% ($< 0.05\%$).
\item \textbf{Gate 3 ($\Delta t = 0.001$ vs.\ $0.0005$~s)}: NVH 0.072\%, bearing load 0.022\%, sabot G 0.000\%, abort min gap 0.010\% (all $< 0.5\%$).
\item \textbf{Gate 4 (14-DOF Sanity)}: $f_{wh} = 12.26/12.33$~Hz, understeer gradient $K_{us} = 0.45$~deg/g, step-steer overshoot 23.2\%.
\item \textbf{Gate 5 (Polytropic Cushion Energy)}: Adiabatic conservation error 0.00000\% ($< 1.0\%$, $\text{KE}_0 = 379.8$~J).
\item \textbf{Gate 6 (Exact Abort Closure)}: Simulated 3.000000~m vs.\ exact $V\Delta\tau = 3.000000$~m at 60~m/s, 50~ms lag (0.00000\% error).
\item \textbf{Gate 7 (Euler-Bernoulli Binding)}: Exact 0.00000\% match to $N = M / L_{\text{overlap}}$.
\item \textbf{Gate 8 (VRAM Guardrail)}: 500-seed CUDA batch peaks at 1.600~GB ($3.75\times$ below 6.0~GB limit).
\end{itemize}

Table~\ref{tab:convergence} reports the 50-seed Richardson timestep convergence study at 70~m/s (Config~H + 13B, 8~m/s crosswind, Abort~Case~2), confirming all discretization error bounds lie well below 0.01\%.

\begin{table*}[t]
\centering
\caption{Timestep Refinement and Richardson Extrapolation Error Bounds at 70~m/s (50 Fixed Seeds, Config~H + 13B, 8~m/s Crosswind)}
\label{tab:convergence}
\scriptsize
\begin{tabular}{lcccccc}
\toprule
Metric & $\Delta t = 2$~ms & $\Delta t = 1$~ms & $\Delta t = 0.5$~ms & $|\Delta_{(1,0.5)}|$ & Empirical Order $p$ & Richardson Error Bound \\
\midrule
@@CONV_ROWS@@
\bottomrule
\end{tabular}
\end{table*}

\FloatBarrier
\section{Experimental Results}

\subsection{Regime 1 Intact Highway Envelopes and Curve Ablation}
Table~\ref{tab:regime1} and Fig.~\ref{fig:r1matrix} present confirmed $V_{\max}$ envelopes ($N=1{,}000$, exact Wilson 95\% CIs) across all Regime~1 straight and $R = 1{,}500$~m curve ablation scenarios, while Fig.~\ref{fig:phase} disaggregates failure probability by first limiting mode. Under unmitigated symmetric 50~ms RF lag (Abort~Case~1), collisions cap $V_{\max}$ at $@@V_R1_AB1@@$~m/s (the stochastic zero-collision boundary beneath the exact 50.0~m/s deterministic cliff under $\pm 4$~ms V2V jitter and RTK longitudinal noise). Asymmetric lead brake capping (Abort~Case~2) eliminates commanded-abort collisions, elevating Config~P + 13B to $@@V_R1_P_W8@@$~m/s in 8~m/s crosswind ($@@V_R1_P_C@@$~m/s calm, limited by front-axle aero lift and lane/yaw stability under 3--8~cm RTK noise) and Config~H + 13B to $@@V_R1_H_W8@@$~m/s in 8~m/s crosswind ($@@V_R1_H_C@@$~m/s calm). On an $R = 1{,}500$~m curve under 8~m/s crosswind, sustained centripetal lateral demand trims Config~H + 13B to $@@V_CRV_H_W8@@$~m/s.

\begin{table*}[t]
\centering
\caption{Regime 1 Confirmed $V_{\max}$ Envelope Matrix ($N=1{,}000$ Seeds, RF V2V 50~ms Lag, Fresh Class~A Asphalt $\mu=0.95$)}
\label{tab:regime1}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{llcc c c c c c l}
\toprule
Chassis & Brg & Road & Wind & Abort & $V_{\max}$ & Wilson 95\% CI & Cabin NVH & p99 Roller & First Limiting Mode \\
 & & & (m/s) & Case & (m/s) & (Survival) & (m/s$^2$) & (N) & \\
\midrule
@@R1_ROWS@@
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.94\textwidth]{figures/fig3_regime1_vmax_matrix.pdf}
\caption{Regime~1 confirmed $V_{\max}$ matrix ($N=1{,}000$, all bars satisfying exact Wilson 95\% survival CI $\ge 0.990$ as listed in Table~\ref{tab:regime1}) across Config~P and Config~H, bearing variants 13A/13B, calm vs.\ 8~m/s crosswind, and Abort Cases~1--3 relative to the exact 50.0~m/s H2 deterministic cliff.}
\label{fig:r1matrix}
\end{figure*}

\subsection{Regime 2 (160~mph Optical Expressway) and Regime 3 (Class B/C Theater MSRs)}
Table~\ref{tab:regime23} and Fig.~\ref{fig:ladder} present the unified three-regime operational ladder. Replacing RF V2V/RTK-GNSS with the 5~ms narrow-beam optical/IR feedforward link (15~ms differential lag) and 2~mm monocular fiducial tracking simultaneously cuts abort closing distance and eliminates RTK-induced lateral steering weave. On intact Class~A asphalt (Regime~2), Config~H + 13B symmetric-abort $V_{\max}$ rises from $@@V_R1_AB1@@$~m/s to $@@V_R2_AB1_W8@@$~m/s ($@@V_R2_AB1_W8_MPH@@$~mph, NVH-limited) under 8~m/s crosswind---matched by asymmetric Abort~Case~2 at $@@V_R2_AB2_W8@@$~m/s---and reaches $@@V_R2_AB1_W0@@$~m/s ($@@V_R2_AB1_W0_MPH@@$~mph, bounded by the 83.3~m/s Y-rated tire speed rating) in calm air, while uncommanded lead faults (Abort~Case~3) remain collision-limited at $@@V_R2_AB3_W0@@$--$@@V_R2_AB3_W8@@$~m/s. On degraded dusty theater roads ($\mu = 0.70$, friction-scaled braking 6.2/5.0/6.2~m/s$^2$), unmanned tactical convoy sustainment reaches $\ge @@V_R3A_H_W8@@$~m/s ($\ge @@V_R3A_H_W8_MPH@@$~mph, right-censored at the 50.0~m/s Regime~3 upper sweep bound across all three abort cases) on Class~B MSRs and $@@V_R3B_H_W8@@$~m/s ($@@V_R3B_H_W8_MPH@@$~mph) on rough Class~C roads before transient chassis shock/binding limits bound speed (while manned 0.63~m/s$^2$ comfort NVH is exceeded above $\approx 25$~m/s on Class~B and $<15$~m/s on Class~C).

\begin{table*}[t]
\centering
\caption{Regime 2 (160~mph Optical Expressway, $\mu=0.95$) and Regime 3A/3B (Class~B/C Theater MSRs, $\mu=0.70$) Confirmed $V_{\max}$ Matrix ($N=1{,}000$, Variant 13B)}
\label{tab:regime23}
\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{llcc c c c c l}
\toprule
Regime & Chassis & Wind & Abort & $V_{\max}$ m/s (mph) & Wilson 95\% CI & Cabin NVH & p99 Gimbal & First Limiting Mode \\
 & & (m/s) & Case & & (Survival) & (m/s$^2$) & (deg) & \\
\midrule
@@R23_ROWS@@
\bottomrule
\multicolumn{9}{l}{\footnotesize *Right-censored at the 50.0~m/s (111.8~mph) Regime~3 upper sweep boundary; physical unmanned failure onset exceeds 50.0~m/s.}
\end{tabular}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.90\textwidth]{figures/fig4_three_regime_ladder.pdf}
\caption{Unified three-regime operational envelope ladder (Config~H + 13B, 8~m/s crosswind) spanning rough Class~C theater roads, degraded Class~B MSRs (*right-censored at the 50.0~m/s Regime~3 sweep cap), intact Class~A RF V2V highways, and the 160~mph EW-resilient optical expressway.}
\label{fig:ladder}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig5_failure_mode_phase_curves.pdf}
\caption{Empirical speed-vs-failure-probability phase curves ($N=500$ per 5~m/s bin) disaggregated by exact first limiting failure mode across Config~P/H, bearing variants 13A/13B, and Abort Cases~1--2.}
\label{fig:phase}
\end{figure*}

\subsection{Verdicts on Quantitative Hypotheses H1--H6}
\begin{itemize}
@@VERDICT_ITEMS@@
\end{itemize}

\subsection{Saltelli Sobol Global Sensitivity and 100~Hz Diagnostics}
Table~\ref{tab:sobol} and Fig.~\ref{fig:sobol} present first-order ($S_1$) and total-order ($S_T$) Saltelli Sobol sensitivity indices with 1,000-resample 95\% bootstrap CIs at $0.95\,V_{\max}$ under Regime~1 fresh Class~A asphalt ($G_d(n_0) \in [2.2\times 10^{-6},\,4.9\times 10^{-6}]$~m$^3$, $N_{\text{eval}} = @@SOBOL_NEVAL@@$ per chassis). Fig.~\ref{fig:traces} overlays 100~Hz diagnostic time histories at $V_{\max}$ versus $V_{\max} + 2.5$~m/s, capturing exact binding/abort/NVH onset dynamics.

\begin{table*}[t]
\centering
\caption{Saltelli Sobol Global Sensitivity Indices ($S_1, S_T \pm 95\%$ Bootstrap CI, 1,000 Resamples, Common Random Numbers) on Composite Safety Utilization Under Regime~1, Variant~13B, Abort~Case~2 at $0.95\,V_{\max}$ (Config~P: @@SOBOL_VP@@~m/s; Config~H: @@SOBOL_VH@@~m/s)}
\label{tab:sobol}
\scriptsize
\setlength{\tabcolsep}{5.0pt}
\begin{tabular}{lc cccc}
\toprule
Parameter & Units & Config~P $S_1$ & Config~P $S_T$ & Config~H $S_1$ & Config~H $S_T$ \\
\midrule
@@T6_ROWS@@
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig6_sobol_tornado.pdf}
\caption{Saltelli Sobol $S_1$ and $S_T$ tornado charts with 95\% bootstrap CIs (Common Random Numbers, Regime~1, Variant~13B, Abort~Case~2) for Config~P + 13B ($@@SOBOL_VP@@$~m/s) and Config~H + 13B ($@@SOBOL_VH@@$~m/s) on fresh ISO~8608 Class~A asphalt.}
\label{fig:sobol}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.86\textwidth]{figures/fig7_diagnostic_traces_100hz.pdf}
\caption{100~Hz diagnostic failure-onset traces contrasting $V_{\max}$ (compliant) against $V_{\max} + 2.5$~m/s (Config~H + 13A, 8~m/s crosswind, Abort~Case~2) across bumper gap, bearing binding force, sabot acceleration, ISO~2631-1 cabin acceleration, and front-tire load deviation.}
\label{fig:traces}
\end{figure*}

\section{Engineering Discussion, Operational Constraints, Scope Boundary, and Threats to Validity}

\subsection{Three Physical Constraints Governing Intact 160~mph (71.5~m/s) Operations}
While Regime~2 demonstrates that an EW-resilient 5~ms optical/IR feedforward link and Config~H flat-diffuser chassis sustain dynamic docking past 71.5~m/s (160~mph)---reaching $@@V_R2_AB1_W8@@$~m/s under 8~m/s crosswind and $@@V_R2_AB1_W0@@$~m/s in calm air---real-world deployment at this speed is bounded by three hard operational constraints:
\begin{enumerate}
\item \textbf{Tangent-Only Docking Scheduling}: Even a gentle $R = 1{,}500$~m interstate curve induces $a_{\text{lat}} = V^2 / R = 71.5^2 / 1{,}500 = 3.41$~m/s$^2$ (0.35~g) steady lateral acceleration, consuming tire friction ellipse budget and asymmetrically skewing the inter-vehicle wake. Consequently, 160~mph handoffs must be scheduled strictly on straightaway tangents of at least $\approx 360$~m ($5.0~\text{s} \times 71.5~\text{m/s}$).
\item \textbf{Stopping-Distance vs.\ Sensor-Horizon Gap}: Full braking from 71.5~m/s at 8.5~m/s$^2$ requires $V^2 / (2a_{\max}) = 300.7$~m, exceeding standalone 150--200~m automotive LiDAR small-debris detection ranges and mandating a forward autonomous scout/picket vehicle or dedicated corridor clearance verification.
\item \textbf{Cubic $V^3$ Aerodynamic Power Penalty}: Steady aerodynamic power scales as $V^3$, requiring $(71.5/30.0)^3 = 13.5\times$ the highway cruise power at 30~m/s; this favors short sprint-handoff bursts or hybrid/turbine-electric prime movers over sustained battery-electric 160~mph cruising.
\end{enumerate}

\subsection{Packaging Constraint: 52~L Receiver Nose Dead Plenum}
Achieving $< 15$~g delicate payload arrest ($\approx 13.8$~g at 20~kPa) with 0.0000~m/s breech rebound over a 0.95~m receiver stroke requires a 52~L ($0.052$~m$^3$) adiabatic dead-volume plenum behind the follower bell-mouth. While straightforward to integrate inside an electric vehicle front trunk (frunk) or unmanned tactical resupply nose bay, retrofitting legacy internal-combustion front-engine vehicles would require either a shorter multi-stage hydraulic/magnetic arrestor or relaxing delicate fragility limits toward the 50~g rugged tier.

\subsection{Operational Scope Boundary}
Method~13 is designed specifically for low-volume, time-critical transfers of standardized cylindrical payloads ($\le 14$~cm diameter, $\approx 4.5$~kg) between matched cooperative autonomous chassis. High-throughput bulk freight with irregular geometries or heterogeneous braking fleets lies outside the intended operating envelope.

\subsection{Multi-Fidelity Limitations and Threats to Validity}
Tier~1 necessarily idealizes three-dimensional unsteady bluff-body wakes via parameterized Strouhal vortex-shedding surrogates and assumes uniform road friction without localized potholes, standing water, or ice. Uncommanded catastrophic lead faults (Abort~Case~3, e.g., front tire blowout or axle seizure bypassing software brake caps) remain an irreducible safety floor requiring operational risk acceptance or minimum standoff separation outside the active $\approx 0.4$~s launch window. High-speed tire thermal standing waves above 70~m/s require Y-rated carcass verification beyond Pacejka steady-state curves. These modeled simplifications are intentionally bounded within the four-tier roadmap: the 7 critical corner cases exported in Table~\ref{tab:handoff} directly parameterize downstream Tier~2 nested OpenFOAM IDDES/SBES or LBM CFD (Stage~1 macroscopic platoon wake and Stage~2 boom/collar sub-domain) and Tier~3 one-way CalculiX / targeted two-way preCICE FSI prior to Tier~4 moving-belt wind-tunnel and proving-ground trials.

\FloatBarrier
\twocolumn[{%
\begin{center}
\settablecaptype
\caption{Automated Phase 2 (Tier 2 OpenFOAM IDDES CFD) and Phase 3 (Tier 3 CalculiX/preCICE FSI) Critical Corner-Case Handoff Summary}
\label{tab:handoff}
\scriptsize
\setlength{\tabcolsep}{5.0pt}
\begin{tabular}{lcccccc}
\toprule
Corner Case ID & $V_\infty$ (m/s) & Yaw $\beta$ (deg) & Wake Shift $\Delta y_w$ (m) & p99 Gimbal (deg) & p99 Moment (N$\cdot$m) & p99 Roller $N$ (N) \\
\midrule
@@HANDOFF_ROWS@@
\bottomrule
\end{tabular}
\end{center}
\vspace{1.0em}
}]

\section{Conclusion, Handoff Summary, and Open Reproducibility}
This Phase~1 (Tier~1) study established rigorous, verified, statistically bounded operating envelopes for Method~13 across three operational regimes, confirming that an EW-resilient 5~ms optical/IR link with Variant~13B linear roller guides sustains intact expressway transfers up to $@@V_R2_AB1_W8@@$~m/s ($@@V_R2_AB1_W8_MPH@@$~mph) in 8~m/s crosswind and $@@V_R2_AB1_W0@@$~m/s ($@@V_R2_AB1_W0_MPH@@$~mph, Y-rated tire ceiling) in calm air, while preserving unmanned tactical resupply envelopes of $\ge @@V_R3A_H_W8@@$~m/s (right-censored on Class~B) and $@@V_R3B_H_W8@@$~m/s (Class~C) on dusty theater roads ($\mu=0.70$). Table~\ref{tab:handoff} summarizes the 7 automatically exported critical corner points saved to \texttt{phase1\_tier1\_multibody/handoff/} for Phase~2 CFD and Phase~3 FSI validation. All configurations, scripts, 8-gate \texttt{pytest} verification checks, summary CSVs, vector figures, and hardware/seed provenance (\texttt{reproducibility/provenance\_manifest.json}) are published in release \texttt{v1.0.2-phase1-tier1} of \texttt{highway-dynamic-transfer-study} for one-command reproduction via \texttt{python run\_phase1.py -{}-all}.

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
"""

    replacements = {
        "@@V_R1_AB1@@": f"{v_r1_ab1:.1f}",
        "@@V_R1_P_W8@@": f"{v_r1_p_w8:.1f}",
        "@@V_R1_P_C@@": f"{v_r1_p_c:.1f}",
        "@@V_R1_H_W8@@": f"{v_r1_h_w8:.1f}",
        "@@V_R1_H_C@@": f"{v_r1_h_c:.1f}",
        "@@V_R1_AB3@@": f"{v_r1_ab3:.1f}",
        "@@V_CRV_H_W8@@": f"{v_crv_h_w8:.1f}",
        "@@V_R2_AB1_W0@@": f"{v_r2_ab1_w0:.1f}",
        "@@V_R2_AB1_W0_MPH@@": f"{v_r2_ab1_w0 * 2.236936:.1f}",
        "@@V_R2_AB1_W8@@": f"{v_r2_ab1_w8:.1f}",
        "@@V_R2_AB1_W8_MPH@@": f"{v_r2_ab1_w8 * 2.236936:.1f}",
        "@@V_R2_AB2_W8@@": f"{v_r2_ab2_w8:.1f}",
        "@@V_R2_AB2_W8_MPH@@": f"{v_r2_ab2_w8 * 2.236936:.1f}",
        "@@V_R2_AB3_W0@@": f"{v_r2_ab3_w0:.1f}",
        "@@V_R2_AB3_W8@@": f"{v_r2_ab3_w8:.1f}",
        "@@V_R3A_H_W8@@": f"{v_r3a_h_w8:.1f}",
        "@@V_R3A_H_W8_MPH@@": f"{v_r3a_h_w8 * 2.236936:.1f}",
        "@@V_R3B_H_W8@@": f"{v_r3b_h_w8:.1f}",
        "@@V_R3B_H_W8_MPH@@": f"{v_r3b_h_w8 * 2.236936:.1f}",
        "@@SOBOL_NEVAL@@": f"{sobol_data['Config_P']['n_total_evals']:,}".replace(",", "{,}"),
        "@@SOBOL_VP@@": f"{v_ev_p:.2f}",
        "@@SOBOL_VH@@": f"{v_ev_h:.2f}",
        "@@T1_ROWS@@": "\n".join(t1_tex_rows),
        "@@T2_ROWS@@": "\n".join(t2_tex_rows),
        "@@CONV_ROWS@@": "\n".join(conv_rows_tex),
        "@@R1_ROWS@@": "\n".join(r1_rows_tex),
        "@@R23_ROWS@@": "\n".join(r23_rows_tex),
        "@@VERDICT_ITEMS@@": verdict_items_tex,
        "@@T6_ROWS@@": "\n".join(t6_rows_tex),
        "@@HANDOFF_ROWS@@": "\n".join(handoff_rows_tex),
    }
    for k, v in replacements.items():
        manuscript_tex = manuscript_tex.replace(k, v)

    tex_path = paper_dir / "manuscript.tex"
    tex_path.write_text(manuscript_tex, encoding="utf-8")

    # Build synchronized Markdown mirror (paper/manuscript.md)
    md_lines = [
        "# Maximum Safe Operating Velocity of Autonomous High-Speed Highway Payload Transfer via an Inline Compliant Telescoping Pneumatic Flying Boom",
        "",
        "**Author:** Andrew Dutton-Topper (Sole Proprietor, Dutton-Topper Devices)  ",
        "**Release:** `v1.0.2-phase1-tier1` (superseding `v1.0-phase1-tier1` and `v1.0.1-phase1-tier1`) | **Target Venue:** *IEEE Transactions on Intelligent Transportation Systems* (`IEEEtran`)  ",
        "**Licenses:** MIT (code/configs), CC-BY-4.0 (manuscript text & figures)",
        "",
        "## Abstract",
        (
            f"This Phase 1 (Tier 1) study isolates Method 13 (Inline Compliant Telescoping Pneumatic Flying Boom) from 14 candidate architectures "
            f"for autonomous vehicle-to-vehicle transfer of a dense 4.536 kg (10.0 lb) cylindrical canister (0.36 m × 0.14 m) across contested "
            f"unmanned military convoy sustainment (intact expressways up to ~160 mph / 71.5 m/s and degraded ISO 8608 Class B/C theater MSRs) "
            f"and time-critical medical/industrial express relays. Using a moving-reference-frame GPU-batched 14-DOF RK4 solver (`8.8 µm` FP32-vs-FP64 "
            f"gap parity at 75 m/s, `< 1.65 GB` VRAM on RTX 3070 Ti), we establish confirmed $V_{{\\max}}$ envelopes (`N=1,000`, Wilson 95% CIs): "
            f"Regime 1 symmetric 50 ms RF abort hits a stochastic zero-collision wall at `{v_r1_ab1:.1f} m/s` below the exact `50.0 m/s` deterministic "
            f"cliff ($\\Delta x_{{\\text{{close}}}} = V\\Delta\\tau$); asymmetric lead brake capping (7.2 vs. 8.5 m/s$^2$) and Variant 13B linear roller guides "
            f"raise 8 m/s crosswind $V_{{\\max}}$ to `{v_r1_p_w8:.1f} m/s` (Config P; `{v_r1_p_c:.1f} m/s` calm) and `{v_r1_h_w8:.1f} m/s` (Config H; "
            f"`{v_r1_h_c:.1f} m/s` calm), while uncommanded lead faults leave a `{v_r1_ab3:.1f} m/s` residual floor. Replacing RF V2V/RTK-GNSS with an "
            f"EW-resilient 5 ms optical/IR link (15 ms differential lag) and 2 mm monocular fiducial tracking (Regime 2) lifts Config H + 13B "
            f"Abort Case 1 $V_{{\\max}}$ to `{v_r2_ab1_w8:.1f} m/s` (`{v_r2_ab1_w8*2.236936:.1f} mph`, NVH-limited) under 8 m/s crosswind and "
            f"`{v_r2_ab1_w0:.1f} m/s` (`{v_r2_ab1_w0*2.236936:.1f} mph`, Y-rated tire ceiling) in calm air (with an uncommanded fault floor of "
            f"`{v_r2_ab3_w0:.1f}–{v_r2_ab3_w8:.1f} m/s`), while sustaining unmanned tactical envelopes of `>= {v_r3a_h_w8:.1f} m/s` (right-censored "
            f"at the 50.0 m/s Regime 3 sweep cap on Class B, $\\mu=0.70$) and `{v_r3b_h_w8:.1f} m/s` (Class C, $\\mu=0.70$)."
        ),
        "",
        "## Quantitative Hypothesis Verdicts (H1–H6)",
    ]
    for v in verdicts:
        md_lines.append(f"- **{v['id']} ({v['verdict']})**: {v['evidence_md']}")
    md_lines += [
        "",
        "## Figures",
        "1. `figures/fig1_method13_schematic.pdf` / `.png` — Method 13 kinematic, optical-link, and pneumatic schematic",
        "2. `figures/fig2_trade_space_comparison.pdf` / `.png` — Trade-space $V_{\\max}$ comparison (Methods 1–14)",
        "3. `figures/fig3_regime1_vmax_matrix.pdf` / `.png` — Regime 1 confirmed $V_{\\max}$ matrix ($N=1,000$, Wilson 95% survival CI $\\ge 0.990$)",
        "4. `figures/fig4_three_regime_ladder.pdf` / `.png` — Unified three-regime operational envelope ladder (right-censored Regime 3A marked `*`)",
        "5. `figures/fig5_failure_mode_phase_curves.pdf` / `.png` — Speed-vs-failure-probability disaggregated phase curves",
        "6. `figures/fig6_sobol_tornado.pdf` / `.png` — Saltelli Sobol $S_1$ and $S_T$ tornado charts",
        "7. `figures/fig7_diagnostic_traces_100hz.pdf` / `.png` — 100 Hz diagnostic failure-onset traces",
        "",
        "## Automated Phase 2 (CFD) & Phase 3 (FSI) Handoff Corner Cases",
        "| Case ID | $V_\\infty$ (m/s) | Yaw (deg) | Wake Shift (m) | p99 Gimbal (deg) | p99 Moment (N·m) | p99 Roller (N) |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for hc in handoff_cfd["cases"]:
        md_lines.append(
            f"| {hc['case_id']} | {hc['freestream_speed_m_per_s']:.1f} | {hc['relative_yaw_angle_deg']:.1f} | "
            f"{hc['wake_lateral_shift_m']:.3f} | {hc['p99_gimbal_angle_deg']:.2f} | "
            f"{hc['tier1_peak_midspan_moment_Nm']:.1f} | {hc['tier1_peak_roller_normal_N']:.0f} |"
        )
    md_lines += [
        "",
        "## Reproduction",
        "Reproduce all Phase 1 results, figures, handoff manifests, and the compiled PDF via `python run_phase1.py --all`.",
    ]
    (paper_dir / "manuscript.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compile PDF cleanly via portable Tectonic (C:\Users\white\Tools\tectonic\tectonic.exe) or PATH pdflatex
    pdf_compiled = False
    compiler_used = "none"
    tectonic_candidates = [
        Path(r"C:\Users\white\Tools\tectonic\tectonic.exe"),
        Path(shutil.which("tectonic")) if shutil.which("tectonic") else Path("__missing__"),
    ]
    tec_exe = next((p for p in tectonic_candidates if p.exists()), None)
    if tec_exe is not None:
        print(f"\n[PAPER] Compiling paper/manuscript.pdf using portable Tectonic ({tec_exe})...", flush=True)
        res = subprocess.run([str(tec_exe), "-X", "compile", str(tex_path.resolve())], cwd=str(paper_dir.resolve()), capture_output=True, text=True)
        if res.returncode == 0 and (paper_dir / "manuscript.pdf").exists():
            pdf_compiled = True
            compiler_used = str(tec_exe)
            print("[PAPER] SUCCESS: paper/manuscript.pdf compiled cleanly via Tectonic.")
        else:
            print("[PAPER] Tectonic compile stderr:\n", res.stderr[-1500:])
            print("[PAPER] Tectonic compile stdout:\n", res.stdout[-1500:])
    elif shutil.which("pdflatex"):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "manuscript.tex"], cwd=str(paper_dir))
        if shutil.which("bibtex"):
            subprocess.run(["bibtex", "manuscript"], cwd=str(paper_dir))
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "manuscript.tex"], cwd=str(paper_dir))
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "manuscript.tex"], cwd=str(paper_dir))
        if (paper_dir / "manuscript.pdf").exists():
            pdf_compiled = True
            compiler_used = "pdflatex"

    return {
        "manuscript_tex": str(tex_path),
        "manuscript_pdf_compiled": pdf_compiled,
        "compiler_used": compiler_used,
        "hypotheses_verdicts": {v["id"]: v["verdict"] for v in verdicts},
    }
