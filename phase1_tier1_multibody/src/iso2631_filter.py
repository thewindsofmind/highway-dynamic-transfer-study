"""Online 1000 Hz ISO 2631-1:1997 frequency weighting filters (W_k vertical, W_d horizontal).

Implemented as exact bilinear-transformed second-order sections (SOS) that run
vectorized on PyTorch CUDA inside the fixed-step integration loop so cabin RMS
acceleration is accumulated on-the-fly without storing full 1000 Hz waveforms.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
from scipy import signal


def _iso2631_analog_tf(weighting: str) -> Tuple[np.ndarray, np.ndarray]:
    """Construct continuous-time transfer function H(s) = H_h(s)*H_l(s)*H_t(s)*H_s(s) per ISO 2631-1:1997 Annex A."""
    # Band-limiting filter (common to W_k and W_d): f1 = 0.4 Hz, f2 = 100 Hz, Q1 = Q2 = 1/sqrt(2)
    w1 = 2.0 * math.pi * 0.4
    w2 = 2.0 * math.pi * 100.0
    q1 = 1.0 / math.sqrt(2.0)

    # H_h(s) = s^2 / (s^2 + (w1/q1)*s + w1^2)
    b_h = np.array([1.0, 0.0, 0.0])
    a_h = np.array([1.0, w1 / q1, w1 * w1])

    # H_l(s) = w2^2 / (s^2 + (w2/q1)*s + w2^2)
    b_l = np.array([w2 * w2])
    a_l = np.array([1.0, w2 / q1, w2 * w2])

    if weighting.lower() == "wk":
        # Acceleration-velocity transition: f3 = 12.5 Hz, f4 = 12.5 Hz, Q4 = 0.63
        w3 = 2.0 * math.pi * 12.5
        w4 = 2.0 * math.pi * 12.5
        q4 = 0.63
        b_t = np.array([w4 * w4 / w3, w4 * w4])
        a_t = np.array([1.0, w4 / q4, w4 * w4])

        # Upward step: f5 = 2.37 Hz, Q5 = 0.91, f6 = 3.35 Hz, Q6 = 0.91
        w5 = 2.0 * math.pi * 2.37
        q5 = 0.91
        w6 = 2.0 * math.pi * 3.35
        q6 = 0.91
        b_s = np.array([1.0, w5 / q5, w5 * w5]) * (w6 * w6 / (w5 * w5))
        a_s = np.array([1.0, w6 / q6, w6 * w6])
    elif weighting.lower() == "wd":
        # Horizontal weighting W_d: f3 = 2.0 Hz, f4 = 2.0 Hz, Q4 = 0.63; no upward step
        w3 = 2.0 * math.pi * 2.0
        w4 = 2.0 * math.pi * 2.0
        q4 = 0.63
        b_t = np.array([w4 * w4 / w3, w4 * w4])
        a_t = np.array([1.0, w4 / q4, w4 * w4])
        b_s = np.array([1.0])
        a_s = np.array([1.0])
    else:
        raise ValueError(f"Unknown ISO 2631-1 weighting: {weighting}")

    b = np.polymul(np.polymul(b_h, b_l), np.polymul(b_t, b_s))
    a = np.polymul(np.polymul(a_h, a_l), np.polymul(a_t, a_s))
    return b, a


def design_iso2631_sos(weighting: str, fs_hz: float) -> np.ndarray:
    """Return digital SOS matrix [n_sections, 6] for ISO 2631-1 W_k or W_d at sample rate fs_hz."""
    b, a = _iso2631_analog_tf(weighting)
    bz, az = signal.bilinear(b, a, fs=fs_hz)
    sos = signal.tf2sos(bz, az)
    return sos.astype(np.float64)


class BatchedISO2631Filter:
    """Vectorized Direct-Form-II Transposed SOS filter bank running on PyTorch tensors."""

    def __init__(
        self,
        weighting: str,
        fs_hz: float,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        sos_np = design_iso2631_sos(weighting, fs_hz)
        # Keep internal SOS filter coefficients & state in float64 to prevent low-frequency (0.4 Hz)
        # pole quantization error at 1000 Hz sample rate, returning output cast to requested dtype.
        self.n_sec = sos_np.shape[0]
        self.b0 = torch.tensor(sos_np[:, 0], device=device, dtype=torch.float64)
        self.b1 = torch.tensor(sos_np[:, 1], device=device, dtype=torch.float64)
        self.b2 = torch.tensor(sos_np[:, 2], device=device, dtype=torch.float64)
        self.a1 = torch.tensor(sos_np[:, 4], device=device, dtype=torch.float64)
        self.a2 = torch.tensor(sos_np[:, 5], device=device, dtype=torch.float64)
        self.z1 = torch.zeros((self.n_sec, batch_size), device=device, dtype=torch.float64)
        self.z2 = torch.zeros((self.n_sec, batch_size), device=device, dtype=torch.float64)
        self.out_dtype = dtype

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """Advance filter by one sample for batch x [B] and return weighted acceleration [B]."""
        y = x.to(torch.float64)
        for s in range(self.n_sec):
            out = self.b0[s] * y + self.z1[s]
            new_z1 = self.b1[s] * y - self.a1[s] * out + self.z2[s]
            new_z2 = self.b2[s] * y - self.a2[s] * out
            self.z1[s] = new_z1
            self.z2[s] = new_z2
            y = out
        return y.to(self.out_dtype)
