"""Dual-track ISO 8608:2016 Class A spatial road elevation generator and Golden-Car IRI verifier.

Convention Note (ISO 8608:2016 Table C.1):
  ISO 8608 defines roughness classes via one-sided displacement PSD at spatial
  frequency n_0 = 0.1 cycles/m:
      G_d(n) = G_d(n_0) * (n / n_0)^(-w),   w = 2.0
  Equivalently, in angular spatial frequency Omega = 2*pi*n (rad/m) with
  Omega_0 = 1.0 rad/m:
      G_d(Omega) = G_d(Omega_0) * (Omega / Omega_0)^(-w)
  where G_d(Omega_0 = 1 rad/m) = G_d(n_0 = 0.1 cyc/m) * (2*pi) / 100
                               = G_d(n_0) / 15.915494309.

  For fresh Class A dry asphalt (IRI in [0.8, 1.2] m/km):
    - G_d(n_0 = 0.1 cyc/m) in [2.2e-6, 4.9e-6] m^3  (nominal 3.5e-6 m^3 -> IRI ~ 1.01 m/km)
    - G_d(Omega_0 = 1 rad/m) in [1.38e-7, 3.08e-7] m^3/rad (nominal 2.20e-7 m^3/rad)
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
from scipy import linalg, signal


ISO8608_N0_TO_OMEGA0_FACTOR = (2.0 * math.pi) / 100.0  # 1 / 15.915494309


def gd_n0_to_omega0(gd_n0_m3: float) -> float:
    """Convert ISO 8608 G_d(n_0 = 0.1 cycles/m) [m^3] to G_d(Omega_0 = 1 rad/m) [m^3/rad]."""
    return gd_n0_m3 * ISO8608_N0_TO_OMEGA0_FACTOR


def generate_iso8608_dual_track_batch(
    batch_size: int,
    gd_n0_batch: np.ndarray | float,
    length_m: float = 5000.0,
    dx_m: float = 0.05,
    waviness_w: float = 2.0,
    wavelength_min_m: float = 0.35,
    wavelength_max_m: float = 90.0,
    track_width_m: float = 1.66,
    coherence_rho: float = 0.35,
    contact_patch_length_m: float = 0.16,
    seed: int = 20260101,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    return_raw: bool = False,
    shared_phases: bool = False,
) -> Dict[str, torch.Tensor]:
    """Synthesize a batch of coherent dual-track ISO 8608 Class A profiles on GPU/CPU.

    Uses chunked FFT synthesis (chunk <= 64) to keep peak GPU VRAM strictly minimal
    (< 1.2 GB even for B = 500 seeds over a 5 km highway at dx = 0.05 m).
    """
    n_pts = int(round(length_m / dx_m))
    if n_pts % 2 != 0:
        n_pts += 1

    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    if np.ndim(gd_n0_batch) == 0:
        gd_n0_arr = torch.full((batch_size, 1), float(gd_n0_batch), device=dev, dtype=torch.float64)
    else:
        gd_n0_arr = torch.as_tensor(gd_n0_batch, device=dev, dtype=torch.float64).view(batch_size, 1)

    gd_om0 = gd_n0_arr * ISO8608_N0_TO_OMEGA0_FACTOR  # [B, 1]

    freqs_n = torch.fft.rfftfreq(n_pts, d=dx_m, device=dev, dtype=torch.float64)
    omega = 2.0 * math.pi * freqs_n
    d_omega = 2.0 * math.pi / (n_pts * dx_m)

    om_min = 2.0 * math.pi / wavelength_max_m
    om_max = 2.0 * math.pi / wavelength_min_m
    active = (omega >= om_min) & (omega <= om_max)

    om_safe = torch.where(active, omega, torch.ones_like(omega))
    psd_shape = torch.where(active, om_safe.pow(-waviness_w), torch.zeros_like(omega)).unsqueeze(0)

    coh = torch.exp(-coherence_rho * track_width_m * omega).unsqueeze(0)
    coh_orth = torch.sqrt(torch.clamp(1.0 - coh * coh, min=0.0))

    arg = omega * contact_patch_length_m / 2.0
    sinc_env = torch.where(arg > 1e-12, torch.sin(arg) / arg, torch.ones_like(arg)).unsqueeze(0)
    j_om = torch.complex(torch.zeros_like(omega), omega).unsqueeze(0)

    z_l_env = torch.empty((batch_size, n_pts), device=dev, dtype=dtype)
    z_r_env = torch.empty((batch_size, n_pts), device=dev, dtype=dtype)
    dzdx_l = torch.empty((batch_size, n_pts), device=dev, dtype=dtype)
    dzdx_r = torch.empty((batch_size, n_pts), device=dev, dtype=dtype)
    z_l_raw = torch.empty((batch_size, n_pts), device=dev, dtype=dtype) if return_raw else None
    z_r_raw = torch.empty((batch_size, n_pts), device=dev, dtype=dtype) if return_raw else None

    chunk = 64
    n_freq = omega.numel()
    if shared_phases:
        base_phase_l = torch.rand((1, n_freq), generator=gen, device=dev, dtype=torch.float64) * (2.0 * math.pi)
        base_phase_ind = torch.rand((1, n_freq), generator=gen, device=dev, dtype=torch.float64) * (2.0 * math.pi)
    for start in range(0, batch_size, chunk):
        end = min(start + chunk, batch_size)
        c_sz = end - start
        gd_om_c = gd_om0[start:end] * psd_shape
        amp = torch.sqrt(2.0 * gd_om_c * d_omega) * (n_pts / 2.0)

        if shared_phases:
            phase_l = base_phase_l.expand(c_sz, n_freq)
            phase_ind = base_phase_ind.expand(c_sz, n_freq)
        else:
            phase_l = torch.rand((c_sz, n_freq), generator=gen, device=dev, dtype=torch.float64) * (2.0 * math.pi)
            phase_ind = torch.rand((c_sz, n_freq), generator=gen, device=dev, dtype=torch.float64) * (2.0 * math.pi)

        spec_l = amp * torch.complex(torch.cos(phase_l), torch.sin(phase_l))
        spec_ind = amp * torch.complex(torch.cos(phase_ind), torch.sin(phase_ind))
        spec_r = coh * spec_l + coh_orth * spec_ind
        spec_l[:, 0] = 0.0
        spec_r[:, 0] = 0.0

        if return_raw and z_l_raw is not None and z_r_raw is not None:
            z_l_raw[start:end] = torch.fft.irfft(spec_l, n=n_pts, dim=-1).to(dtype)
            z_r_raw[start:end] = torch.fft.irfft(spec_r, n=n_pts, dim=-1).to(dtype)

        spec_l_env = spec_l * sinc_env
        spec_r_env = spec_r * sinc_env
        z_l_env[start:end] = torch.fft.irfft(spec_l_env, n=n_pts, dim=-1).to(dtype)
        z_r_env[start:end] = torch.fft.irfft(spec_r_env, n=n_pts, dim=-1).to(dtype)
        dzdx_l[start:end] = torch.fft.irfft(spec_l_env * j_om, n=n_pts, dim=-1).to(dtype)
        dzdx_r[start:end] = torch.fft.irfft(spec_r_env * j_om, n=n_pts, dim=-1).to(dtype)

    out = {
        "z_left": z_l_env,
        "z_right": z_r_env,
        "dzdx_left": dzdx_l,
        "dzdx_right": dzdx_r,
        "dx_m": torch.tensor(dx_m, device=dev, dtype=torch.float64),
        "length_m": torch.tensor(n_pts * dx_m, device=dev, dtype=torch.float64),
    }
    if return_raw and z_l_raw is not None and z_r_raw is not None:
        out["z_left_raw"] = z_l_raw
        out["z_right_raw"] = z_r_raw
    return out


def sample_road_at_x(
    road_profile: torch.Tensor,
    x_global_fp64: torch.Tensor,
    dx_m: float,
    batch_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linearly interpolate a [B, N] spatial road profile using FP64 absolute x_global [B]."""
    n_pts = road_profile.shape[1]
    length_m = n_pts * dx_m
    x_wrapped = torch.remainder(x_global_fp64, length_m)
    idx_f = x_wrapped / dx_m
    idx0 = torch.floor(idx_f).to(torch.long) % n_pts
    idx1 = (idx0 + 1) % n_pts
    frac = (idx_f - torch.floor(idx_f)).to(road_profile.dtype)

    b_idx = batch_idx if batch_idx is not None else torch.arange(road_profile.shape[0], device=road_profile.device)
    v0 = road_profile[b_idx, idx0]
    v1 = road_profile[b_idx, idx1]
    return v0 + frac * (v1 - v0)


def estimate_iso8608_waviness_and_iri(
    z_profile: np.ndarray,
    dx_m: float = 0.05,
) -> Tuple[float, float, float]:
    """Compute empirical PSD waviness w, G_d(Omega_0=1), and ASTM E1926 Golden-Car IRI [m/km]."""
    z = np.asarray(z_profile, dtype=np.float64)
    n_pts = z.size
    length_m = n_pts * dx_m

    # Welch PSD estimation in cycles/m -> convert to G_d(Omega) = P_n / (2*pi)
    f_n, p_n = signal.welch(z, fs=1.0 / dx_m, nperseg=min(8192, n_pts // 2))
    omega = 2.0 * np.pi * f_n
    gd_om = p_n / (2.0 * np.pi)

    fit_mask = (omega >= 2.0 * np.pi / 50.0) & (omega <= 2.0 * np.pi / 1.0) & (gd_om > 0)
    slope, intercept = np.polyfit(np.log10(omega[fit_mask]), np.log10(gd_om[fit_mask]), 1)
    waviness_w = float(-slope)
    gd_om0_est = float(10.0 ** intercept)

    # Golden Car IRI at 80 km/h (22.2222 m/s), ASTM E1926 / World Bank
    v_ref = 80.0 / 3.6
    dt = dx_m / v_ref
    k1, k2, c, mu = 653.0, 63.3, 6.0, 0.15
    a_mat = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-k2, -c, k2, c],
            [0.0, 0.0, 0.0, 1.0],
            [k2 / mu, c / mu, -(k1 + k2) / mu, -c / mu],
        ],
        dtype=np.float64,
    )
    b_vec = np.array([[0.0], [0.0], [0.0], [k1 / mu]], dtype=np.float64)
    aug = np.zeros((5, 5), dtype=np.float64)
    aug[:4, :4] = a_mat * dt
    aug[:4, 4:5] = b_vec * dt
    exp_aug = linalg.expm(aug)
    ad = exp_aug[:4, :4]
    bd = exp_aug[:4, 4]

    # 250 mm moving-average baselength per ASTM E1926
    win = max(1, int(round(0.25 / dx_m)))
    z_ma = np.convolve(z, np.ones(win) / win, mode="same")

    state = np.zeros(4, dtype=np.float64)
    rectified_slope_sum = 0.0
    for i in range(n_pts):
        state = ad @ state + bd * z_ma[i]
        rectified_slope_sum += abs(state[1] - state[3])
    iri_m_per_km = float((rectified_slope_sum * dt / length_m) * 1000.0)
    return waviness_w, gd_om0_est, iri_m_per_km
