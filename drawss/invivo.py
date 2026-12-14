"""In vivo FlowMRI-Net 4-point phase decoding and 3D classical wall operators."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

MU = 0.004
VENC_CM_S = 150.0
SPACING_CM = (0.25, 0.25, 0.25)


def decode_4pt_velocity(im4: np.ndarray, venc_cm_s: float = VENC_CM_S):
    ref = im4[0]
    mag = np.abs(ref)
    u = np.stack([np.angle(im4[d + 1] * np.conj(ref)) * (venc_cm_s / np.pi) for d in range(3)], axis=-1)
    return mag, u


def compute_3d_classical_invivo(mag: np.ndarray, u_cm_s: np.ndarray, mask: np.ndarray, sp_cm=SPACING_CM):
    eroded = binary_erosion(mask)
    wall = mask & (~eroded)
    outside = binary_dilation(mask, iterations=2) & (~mask)
    m_blood = float(np.median(mag[eroded])) if eroded.any() else float(np.median(mag[mask]))
    m_static = float(np.median(mag[outside])) if outside.any() else 0.0
    if m_blood > m_static + 1e-4:
        phi_b = np.clip((mag - m_static) / (m_blood - m_static), 0.05, 1.0)
    else:
        phi_b = np.where(mask, 0.75, 0.0)
    w_flux = np.where(mask, np.clip(mag / max(m_blood, 1e-9), 0.05, 1.0), 0.0)

    dist = distance_transform_edt(mask, sampling=sp_cm).astype(np.float32)
    gx = np.gradient(dist, sp_cm[0], axis=0)
    gy = np.gradient(dist, sp_cm[1], axis=1)
    gz = np.gradient(dist, sp_cm[2], axis=2)
    gn = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-12
    n_vec = np.stack([gx / gn, gy / gn, gz / gn], axis=-1)

    u_mps = u_cm_s / 100.0
    sp_m = tuple(s / 100.0 for s in sp_cm)
    dv_dn = np.zeros_like(u_mps, dtype=np.float32)
    for d in range(3):
        dux = np.gradient(u_mps[..., d], sp_m[0], axis=0)
        duy = np.gradient(u_mps[..., d], sp_m[1], axis=1)
        duz = np.gradient(u_mps[..., d], sp_m[2], axis=2)
        dv_dn[..., d] = n_vec[..., 0] * dux + n_vec[..., 1] * duy + n_vec[..., 2] * duz
    dv_tan = dv_dn - np.sum(dv_dn * n_vec, axis=-1, keepdims=True) * n_vec
    wss_fd = (MU * np.linalg.norm(dv_tan, axis=-1)).astype(np.float32)

    u_tan = u_mps - np.sum(u_mps * n_vec, axis=-1, keepdims=True) * n_vec
    h_m = float(np.mean(sp_m))
    wss_ns = (MU * np.linalg.norm(u_tan, axis=-1) / (np.clip(phi_b, 0.15, 1.0) * h_m)).astype(np.float32)

    return {
        "wall": wall,
        "dist": dist,
        "wss_fd": wss_fd,
        "wss_ns": wss_ns,
        "fd_mean": float(wss_fd[wall].mean()),
        "phi_mean": float(phi_b[wall].mean()),
        "wflux_mean": float(w_flux[wall].mean()),
    }
