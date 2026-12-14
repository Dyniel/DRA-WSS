"""RACLETTE 4D Flow MRI / 0.5 mm CFD I/O and dispersion-coherent dual-VENC decoding."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def load_cfd_ground_truth(pv_path: str | Path) -> Dict[str, Any]:
    import pyvista_zstd

    mesh = pyvista_zstd.read(str(pv_path))
    dims = tuple(int(x) for x in mesh.dimensions)
    spacing_m = tuple(float(x) for x in mesh.spacing)
    spacing_cm = tuple(s * 100.0 for s in spacing_m)
    mask = np.asarray(mesh.point_data["mask"]).astype(bool).reshape(dims, order="F")
    u_cm_s = np.asarray(mesh.point_data["U"]).astype(float).reshape((*dims, 3), order="F") * 100.0
    points_m = np.asarray(mesh.points, dtype=float).reshape((*dims, 3), order="F")
    return {
        "dimensions": dims,
        "spacing_m": spacing_m,
        "spacing_cm": spacing_cm,
        "mask": mask,
        "U_cm_s": u_cm_s,
        "points_m": points_m,
    }


def load_mri_acquisition(pv_path: str | Path) -> Dict[str, Any]:
    import pyvista_zstd

    mesh = pyvista_zstd.read(str(pv_path))
    dims = tuple(int(x) for x in mesh.dimensions)
    spacing_m = tuple(float(x) for x in mesh.spacing)
    spacing_cm = tuple(s * 100.0 for s in spacing_m)
    mask = np.asarray(mesh.point_data["mask"]).astype(bool).reshape(dims, order="F")
    real = np.asarray(mesh.point_data["real"]).astype(float).reshape((*dims, 7), order="F")
    imag = np.asarray(mesh.point_data["imag"]).astype(float).reshape((*dims, 7), order="F")
    signal = real + 1j * imag
    vencs_m_s = np.asarray(mesh.field_data["vencs"], dtype=float)
    points_m = np.asarray(mesh.points, dtype=float).reshape((*dims, 3), order="F")
    return {
        "dimensions": dims,
        "spacing_m": spacing_m,
        "spacing_cm": spacing_cm,
        "mask": mask,
        "signal": signal,
        "venc_low_cm_s": float(vencs_m_s[1]) * 100.0,
        "venc_high_cm_s": float(vencs_m_s[2]) * 100.0,
        "points_m": points_m,
    }


def decode_dispersion_coherent_dual_venc(
    signal: np.ndarray,
    mask: np.ndarray,
    venc_low_cm_s: float,
    venc_high_cm_s: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode Low-VENC, High-VENC, standard Dual-VENC, and dispersion-coherent Dual-VENC velocities."""
    dims = mask.shape
    u_lo = np.zeros((*dims, 3), dtype=float)
    u_hi = np.zeros((*dims, 3), dtype=float)
    u_du = np.zeros((*dims, 3), dtype=float)
    u_coh = np.zeros((*dims, 3), dtype=float)

    ref = signal[..., 0]
    for d in range(3):
        s_lo = signal[..., 1 + 2 * d]
        s_hi = signal[..., 2 + 2 * d]
        phi_lo = np.angle(s_lo * np.conj(ref))
        phi_hi = np.angle(s_hi * np.conj(ref))
        v_lo = phi_lo * (venc_low_cm_s / np.pi)
        v_hi = phi_hi * (venc_high_cm_s / np.pi)
        k_wrap = np.round((v_hi - v_lo) / (2.0 * venc_low_cm_s))
        v_du = v_lo + 2.0 * venc_low_cm_s * k_wrap

        mag_lo = np.abs(s_lo)
        mag_hi = np.abs(s_hi)
        dephasing = np.clip(1.0 - mag_lo / (mag_hi + 1e-12), 0.0, 1.0)
        phase_incon = np.abs(v_du - v_hi) / venc_low_cm_s
        w_lo = np.exp(-4.0 * (dephasing**2 + phase_incon**2))
        v_coh = w_lo * v_du + (1.0 - w_lo) * v_hi

        u_lo[..., d] = np.where(mask, v_lo, 0.0)
        u_hi[..., d] = np.where(mask, v_hi, 0.0)
        u_du[..., d] = np.where(mask, v_du, 0.0)
        u_coh[..., d] = np.where(mask, v_coh, 0.0)

    return u_lo, u_hi, u_du, u_coh
