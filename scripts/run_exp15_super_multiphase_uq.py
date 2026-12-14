"""Exp 15: Complete Oblique-Aligned Recomputation of Remaining RACLETTE Experiments.

Recomputes ALL remaining experiments using methodology/wss_v5_final/oblique_wss.py
(exact 4x4 affine basis A_mat + world-XYZ normals R_mat @ n_ijk):
  1. Multi-resolution Super cohort (n=75: 25 geometries x {1, 2, 4} mm) with both
     subject-level and background-level leave-one-out + clustered paired bootstrap 95% CIs.
  2. Full cardiac cycle (M=33 independent backgrounds x 13 phases = 429 volumes):
     periodic trapezoidal vs uniform quadrature TAWSS, diastolic MAE & <0 rates,
     vectorial OSI from oblique-aligned 2mm FD, and saved 429 wall volumes for 3D TAWSS.
  3. Complete 12-configuration reference-construction sweep on ALL 130 aligned aortas
     (d in {0.5, 1.0, 1.5, 2.0} mm x sigma in {0.8, 1.0, 1.2} vox) -> exact [s_min, s_max],
     call flips, deferral, and FDP at tau = 2.5 Pa (Table S3).
  4. Aligned Global 33-fold LOBO full table (Table S1) with 28-bg win counts,
     paired bootstrap CIs (Table S2), Anatomy-level Hierarchical Jackknife+ & Joint
     Meas+Ref Envelope triage (Table 7), Split Clopper-Pearson + Bonferroni (Table S4),
     Bottom-25% rank stability (Table S5), voxel- vs surface-area-weighted aggregation,
     and regional MAE stratification (lower desc / mid-thoracic / arch).
  5. Oblique-aligned 33-background VENC perturbation (Dual / High-450 / Low-150),
     33-background index-aligned 4x4x4 box-averaged CFD volumes (aligned_boxavg_33bg.npz),
     and 12 unseen-background acquisition perturbation volumes (aligned_perturb_12.npz)
     for complete 3D DRA-WSS evaluation in exp16.

Output:
  results/exp15_aligned_super_multiphase_uq_triage.json
  results/aligned_multiphase_33bg_429.npz
  results/aligned_perturb_12.npz
  results/aligned_boxavg_33bg.npz
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage, stats
from scipy.ndimage import uniform_filter

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from drawss.config import FLOWMRI_ROOT, RACLETTE_BASE, RACLETTE_SUPER, RESULTS_DIR as RES, VMR_NPZ
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))

from drawss import io_raclette as solver, io_raclette as source  # noqa: E402
from drawss import calibration as C  # noqa: E402
from drawss.oblique_wss import (  # noqa: E402
    compute_cfd_surface_references_oblique,
    compute_mri_wall_operators_oblique,
    get_oblique_basis,
)

# RACLETTE_BASE imported from drawss.config
# RACLETTE_SUPER imported from drawss.config

PHASES_13 = [0, 2, 4, 6, 8, 9, 11, 13, 15, 17, 19, 21, 23]
N_CYCLE = 25


def periodic_trapezoidal_weights(phases=PHASES_13, period=N_CYCLE) -> np.ndarray:
    t = np.asarray(phases, dtype=np.float64)
    n = len(t)
    w = np.zeros(n, dtype=np.float64)
    for k in range(n):
        dt_prev = (t[k] - t[k - 1]) % period
        dt_next = (t[(k + 1) % n] - t[k]) % period
        w[k] = 0.5 * (dt_prev + dt_next) / period
    return w


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0):
    return C.ridge_fit(X, y, lam=lam)


def ridge_pred(X: np.ndarray, b) -> np.ndarray:
    return C.ridge_apply(b, X)


def log_ridge_fit_pred(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1.0, eps: float = 1e-4) -> np.ndarray:
    b = C.ridge_fit(X_tr, np.log(np.maximum(y_tr, eps)), lam=lam)
    return np.exp(np.clip(C.ridge_apply(b, X_te), -10.0, 5.0))


def paired_cluster_boot(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    idx_by = [np.where(cl == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        ii = np.concatenate([idx_by[p] for p in pick])
        boots[bi] = float(np.mean(diff[ii]))
    return {
        "mean": float(np.mean(diff)),
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
    }


def fast_auroc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true_bin, dtype=bool)
    n1 = int(np.sum(y))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = stats.rankdata(np.asarray(y_score, dtype=np.float64))
    return float((np.sum(ranks[y]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    r = float(stats.pearsonr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    rho = float(stats.spearmanr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    tau = float(stats.kendalltau(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    bias = float(np.mean(err))
    loa = float(1.96 * np.std(err, ddof=1))
    return {"mae": mae, "r2": r2, "pearson_r": r, "spearman_rho": rho, "kendall_tau": tau, "bias": bias, "loa95": loa}


# ---------------------------------------------------------------------------
# 1. SUPER COHORT (n=75: 25 subjects x High/Mid/Low)
# ---------------------------------------------------------------------------
def extract_super_one(subj: str) -> list[dict]:
    sdir = RACLETTE_SUPER / subj
    gt_p = sdir / "GroundTruth" / "aorta_36.pv"
    if not gt_p.exists():
        return []
    gt = source.load_cfd_ground_truth(gt_p)
    meta = json.loads((sdir / "meta_high.json").read_text())
    bg = meta.get("source_background", subj)

    # CFD surface reference once per subject (oblique-aligned, d=1.0 mm, sigma=1.0)
    # Pass dummy wall_pts_m; we only need global surface reference here
    cfd_res = compute_cfd_surface_references_oblique(
        gt, np.zeros((1, 3), dtype=np.float32), d_list=[1.0], sig_list=[1.0], include_higher_order=False
    )
    y_glob = float(cfd_res["refs_glob"]["d1.0_s1.0"])

    out = []
    for res_name, frame in [("High", 18), ("Mid", 9), ("Low", 4)]:
        mp = sdir / "Data" / res_name / f"7p_4DFlow_{frame:02d}.pv"
        mri = source.load_mri_acquisition(mp)
        sig = mri["signal"]
        mask = mri["mask"]
        mag = np.abs(sig[..., 0]).astype(np.float32)
        _, _, _, u_coh_cm = solver.decode_dispersion_coherent_dual_venc(
            sig, mask, mri["venc_low_cm_s"], mri["venc_high_cm_s"]
        )
        u_coh_mps = (u_coh_cm / 100.0).astype(np.float32)
        ops = compute_mri_wall_operators_oblique(u_coh_mps, mag, mask, mri["points_m"])
        wall = ops["wall"]
        out.append({
            "subject": subj,
            "background": bg,
            "resolution": res_name,
            "h_cm": float(ops["h_cm"]),
            "y_glob": y_glob,
            "fd": float(ops["tau_fd"].mean()),
            "ns": float(ops["tau_ns_phib"].mean()),
            "ko": float(ops["tau_ko"].mean()),
            "const05": float(ops["tau_ns05"].mean()),
            "phi_b": float(ops["phi_b"][wall].mean()),
            "w_flux": float(ops["w_flux"][wall].mean()),
        })
    return out


# ---------------------------------------------------------------------------
# 2. FULL-CYCLE MULTIPHASE (33 backgrounds x 13 phases = 429 volumes)
# ---------------------------------------------------------------------------
def extract_multiphase_bg(args):
    subj, bg = args
    sdir = RACLETTE_BASE / subj
    # Load peak mask & basis for consistent wall shell across all 13 phases
    mri_peak = source.load_mri_acquisition(sdir / "Data/7p_4DFlow_09.pv")
    mask_peak = mri_peak["mask"]
    pts_m = mri_peak["points_m"]
    idx = np.argwhere(mask_peak)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, mask_peak.shape)
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))

    # Build oblique basis & wall normal on peak mask
    _, A_mat, _, R_mat, h_vec = get_oblique_basis(pts_m)
    h_m = float(np.mean(h_vec))
    eroded = ndimage.binary_erosion(mask_peak, structure=ndimage.generate_binary_structure(3, 1))
    wall_peak = mask_peak & (~eroded)
    wall_c = wall_peak[sl]
    wall_pts_m = pts_m[sl][wall_c]
    dist_cm = (ndimage.distance_transform_edt(mask_peak) * h_m * 100.0).astype(np.float32)

    phase_recs = []
    vols_5ch = []
    y_walls = []
    fd_walls = []
    ns05_walls = []
    fd_vec_walls = []
    cfd_vec_walls = []

    # Compute world-frame normals once for OSI vector projection
    di, dj, dk = np.gradient(ndimage.distance_transform_edt(mask_peak).astype(np.float32), h_vec[0], h_vec[1], h_vec[2])
    n_ijk = np.stack([di, dj, dk], axis=-1)
    n_ijk = n_ijk / np.maximum(np.linalg.norm(n_ijk, axis=-1, keepdims=True), 1e-8)
    n_world = np.einsum("ab,...b->...a", R_mat, n_ijk).astype(np.float32)
    n_w = n_world[wall_peak]

    for ph in PHASES_13:
        cfd_ph = ph * 4
        gt = source.load_cfd_ground_truth(sdir / f"GroundTruth/aorta_{cfd_ph:02d}.pv")
        mri = source.load_mri_acquisition(sdir / f"Data/7p_4DFlow_{ph:02d}.pv")
        sig = mri["signal"]
        mask = mri["mask"]
        mag = np.abs(sig[..., 0]).astype(np.float32)
        _, _, _, u_coh_cm = solver.decode_dispersion_coherent_dual_venc(
            sig, mask, mri["venc_low_cm_s"], mri["venc_high_cm_s"]
        )
        u_coh_mps = (u_coh_cm / 100.0).astype(np.float32)
        ops = compute_mri_wall_operators_oblique(u_coh_mps, mag, mask, mri["points_m"])
        wall = ops["wall"]

        cfd_res = compute_cfd_surface_references_oblique(
            gt, wall_pts_m, d_list=[1.0], sig_list=[1.0], include_higher_order=False
        )
        y_glob = float(cfd_res["refs_glob"]["d1.0_s1.0"])
        y_w = cfd_res["refs_wall"]["d1.0_s1.0"].astype(np.float32)

        # Also evaluate FD and Const-0.5h NS on the peak wall shell for consistent 3D TAWSS/OSI
        ops_on_peak = compute_mri_wall_operators_oblique(u_coh_mps, mag, mask_peak, pts_m)
        # Vectorial FD on peak wall shell for OSI
        # g_i = (n_ijk . grad_ijk) u_world -> project tangential
        g_vec = np.zeros((int(wall_peak.sum()), 3), dtype=np.float32)
        n_ijk_w = n_ijk[wall_peak]
        for c in range(3):
            gi, gj, gk = np.gradient(u_coh_mps[..., c], h_vec[0], h_vec[1], h_vec[2])
            g_vec[:, c] = n_ijk_w[:, 0] * gi[wall_peak] + n_ijk_w[:, 1] * gj[wall_peak] + n_ijk_w[:, 2] * gk[wall_peak]
        g_dot_n = np.sum(g_vec * n_w, axis=-1, keepdims=True)
        tau_fd_vec = 0.004 * (g_vec - g_dot_n * n_w)

        # CFD vectorial traction approximation on peak wall shell via nearest CFD surface velocity tangent
        # Use CFD u_mps mapped to wall_pts_m (from gt) for OSI reference
        origin_c, A_c, inv_A_c, R_c, h_c = get_oblique_basis(gt["points_m"])
        # Sample CFD velocity 1.0 mm inward along n_w from wall_pts_m
        pts_inw = wall_pts_m + 0.001 * n_w
        ijk_inw = (pts_inw - origin_c) @ inv_A_c.T
        u_cfd_mps = (gt["U_cm_s"] / 100.0).astype(np.float32)
        u_inw = np.column_stack([
            ndimage.map_coordinates(u_cfd_mps[..., c], ijk_inw.T, order=1, mode="nearest")
            for c in range(3)
        ])
        u_inw_tan = u_inw - np.sum(u_inw * n_w, axis=-1, keepdims=True) * n_w
        tau_cfd_vec = (0.004 / 0.001) * u_inw_tan

        vol = np.stack([
            u_coh_mps[sl][..., 0],
            u_coh_mps[sl][..., 1],
            u_coh_mps[sl][..., 2],
            mask_peak[sl].astype(np.float32),
            dist_cm[sl],
        ], axis=0).astype(np.float32)

        phase_recs.append({
            "subject": subj,
            "background": bg,
            "phase": ph,
            "y_glob": y_glob,
            "fd": float(ops["tau_fd"].mean()),
            "ns": float(ops["tau_ns_phib"].mean()),
            "ko": float(ops["tau_ko"].mean()),
            "const05": float(ops["tau_ns05"].mean()),
            "phi_b": float(ops["phi_b"][wall].mean()),
            "w_flux": float(ops["w_flux"][wall].mean()),
        })
        vols_5ch.append(vol)
        y_walls.append(y_w)
        fd_walls.append(ops_on_peak["tau_fd"].astype(np.float32))
        ns05_walls.append(ops_on_peak["tau_ns05"].astype(np.float32))
        fd_vec_walls.append(tau_fd_vec.astype(np.float32))
        cfd_vec_walls.append(tau_cfd_vec.astype(np.float32))

    # Compute OSI on peak wall shell using periodic trapezoidal quadrature
    w_pt = periodic_trapezoidal_weights()
    fd_vecs = np.stack(fd_vec_walls, axis=0)   # (13, N, 3)
    cfd_vecs = np.stack(cfd_vec_walls, axis=0)  # (13, N, 3)

    def calc_osi(vecs):
        num = np.linalg.norm(np.tensordot(w_pt, vecs, axes=(0, 0)), axis=-1)
        den = np.tensordot(w_pt, np.linalg.norm(vecs, axis=-1), axes=(0, 0))
        return 0.5 * (1.0 - num / np.maximum(den, 1e-8))

    osi_fd = calc_osi(fd_vecs)
    osi_cfd = calc_osi(cfd_vecs)

    return {
        "subject": subj,
        "background": bg,
        "phase_recs": phase_recs,
        "wall_c": wall_c,
        "vols_5ch": np.stack(vols_5ch, axis=0),   # (13, 5, X, Y, Z)
        "y_walls": np.stack(y_walls, axis=0),     # (13, N)
        "fd_walls": np.stack(fd_walls, axis=0),   # (13, N)
        "ns05_walls": np.stack(ns05_walls, axis=0),
        "osi_fd": osi_fd.astype(np.float32),
        "osi_cfd": osi_cfd.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 3. 12-CONFIG REFERENCE SWEEP ON ALL 130 ALIGNED AORTAS
# ---------------------------------------------------------------------------
def extract_sweep_130_one(subj: str) -> dict:
    sdir = RACLETTE_BASE / subj
    gt = source.load_cfd_ground_truth(sdir / "GroundTruth/aorta_36.pv")
    cfd_res = compute_cfd_surface_references_oblique(
        gt, np.zeros((1, 3), dtype=np.float32),
        d_list=[0.5, 1.0, 1.5, 2.0],
        sig_list=[0.8, 1.0, 1.2],
        include_higher_order=False,
    )
    return {"subject": subj, "refs_glob": cfd_res["refs_glob"]}


# ---------------------------------------------------------------------------
# 4. 33-BG VENC PERTURBATION + BOX-AVG 4x4x4 CFD + SURFACE-AREA WEIGHTING
# ---------------------------------------------------------------------------
def extract_venc_and_boxavg_one(args):
    subj, bg = args
    sdir = RACLETTE_BASE / subj
    gt = source.load_cfd_ground_truth(sdir / "GroundTruth/aorta_36.pv")
    mri = source.load_mri_acquisition(sdir / "Data/7p_4DFlow_09.pv")
    sig = mri["signal"]
    mask = mri["mask"]
    mag = np.abs(sig[..., 0]).astype(np.float32)
    pts_m = mri["points_m"]

    u_low_cm, u_high_cm, u_du_cm, u_coh_cm = solver.decode_dispersion_coherent_dual_venc(
        sig, mask, mri["venc_low_cm_s"], mri["venc_high_cm_s"]
    )
    ops_dual = compute_mri_wall_operators_oblique((u_coh_cm / 100.0).astype(np.float32), mag, mask, pts_m)
    ops_high = compute_mri_wall_operators_oblique((u_high_cm / 100.0).astype(np.float32), mag, mask, pts_m)
    ops_low = compute_mri_wall_operators_oblique((u_low_cm / 100.0).astype(np.float32), mag, mask, pts_m)

    wall = ops_dual["wall"]
    wall_pts_m = pts_m[wall]
    cfd_res = compute_cfd_surface_references_oblique(
        gt, wall_pts_m, d_list=[1.0], sig_list=[1.0], include_higher_order=False
    )
    y_glob = float(cfd_res["refs_glob"]["d1.0_s1.0"])
    y_wall = cfd_res["refs_wall"]["d1.0_s1.0"].astype(np.float32)

    # Index-aligned 4x4x4 box-averaged 2.0 mm CFD velocity on the MRI grid
    origin_c, A_c, inv_A_c, R_c, h_c = get_oblique_basis(gt["points_m"])
    # Box-average CFD velocity and mask with 4x4x4 uniform filter, then sample at MRI voxel centers
    u_cfd_mps = (gt["U_cm_s"] / 100.0).astype(np.float32)
    u_cfd_box = np.stack([uniform_filter(u_cfd_mps[..., c], size=4, mode="constant") for c in range(3)], axis=-1)
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, mask.shape)
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))
    pts_c = pts_m[sl]
    ijk_c = (pts_c.reshape(-1, 3) - origin_c) @ inv_A_c.T
    u_box_crop = np.zeros(pts_c.shape, dtype=np.float32)
    for c in range(3):
        u_box_crop[..., c] = ndimage.map_coordinates(u_cfd_box[..., c], ijk_c.T, order=1, mode="constant").reshape(pts_c.shape[:3])
    u_box_full = np.zeros_like(u_coh_cm, dtype=np.float32)
    u_box_full[sl] = u_box_crop
    ops_box = compute_mri_wall_operators_oblique(u_box_full, mag, mask, pts_m)

    vol_box = np.stack([
        u_box_crop[..., 0], u_box_crop[..., 1], u_box_crop[..., 2],
        mask[sl].astype(np.float32), ops_dual["dist_cm"][sl],
    ], axis=0).astype(np.float32)

    return {
        "subject": subj,
        "background": bg,
        "y_glob": y_glob,
        "y_wall": y_wall,
        "dual_fd_glob": float(ops_dual["tau_fd"].mean()),
        "high_fd_glob": float(ops_high["tau_fd"].mean()),
        "low_fd_glob": float(ops_low["tau_fd"].mean()),
        "dual_fd_wall": ops_dual["tau_fd"].astype(np.float32),
        "high_fd_wall": ops_high["tau_fd"].astype(np.float32),
        "low_fd_wall": ops_low["tau_fd"].astype(np.float32),
        "box_fd_wall": ops_box["tau_fd"].astype(np.float32),
        "box_ns05_wall": ops_box["tau_ns05"].astype(np.float32),
        "dual_ns05_wall": ops_dual["tau_ns05"].astype(np.float32),
        "vol_box": vol_box,
        "wall_c": wall[sl],
    }


# ---------------------------------------------------------------------------
# 5. 12 UNSEEN-BACKGROUND ACQUISITION PERTURBATION VOLUMES
# ---------------------------------------------------------------------------
def extract_perturb_12_one(args):
    subj, bg, seed_i = args
    sdir = RACLETTE_BASE / subj
    gt = source.load_cfd_ground_truth(sdir / "GroundTruth/aorta_36.pv")
    mri = source.load_mri_acquisition(sdir / "Data/7p_4DFlow_09.pv")
    sig = mri["signal"]
    mask = mri["mask"]
    pts_m = mri["points_m"]
    mag0 = np.abs(sig[..., 0]).astype(np.float32)

    u_low_cm, u_high_cm, _, u_coh_cm = solver.decode_dispersion_coherent_dual_venc(
        sig, mask, mri["venc_low_cm_s"], mri["venc_high_cm_s"]
    )
    u_nom = (u_coh_cm / 100.0).astype(np.float32)

    # Tight crop with extra margin (+3) for 1-voxel dilation
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - 3, 0)
    hi = np.minimum(idx.max(0) + 4, mask.shape)
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))

    struct6 = ndimage.generate_binary_structure(3, 1)
    mask_erode = ndimage.binary_erosion(mask, structure=struct6)
    mask_dilate = ndimage.binary_dilation(mask, structure=struct6)

    # Complex Gaussian noise on raw signal at SNR in {20, 10, 5}
    rng = np.random.default_rng(1000 + seed_i)
    sig_blood_med = float(np.median(mag0[mask]))

    conds = {}
    cond_specs = [
        ("nominal", u_nom, mag0, mask),
        ("venc_450", (u_high_cm / 100.0).astype(np.float32), mag0, mask),
        ("venc_150", (u_low_cm / 100.0).astype(np.float32), mag0, mask),
        ("mask_erode", u_nom, mag0, mask_erode),
        ("mask_dilate", u_nom, mag0, mask_dilate),
    ]
    for snr in [20, 10, 5]:
        sigma_n = sig_blood_med / float(snr)
        noise = (rng.normal(0.0, sigma_n, sig.shape) + 1j * rng.normal(0.0, sigma_n, sig.shape)).astype(sig.dtype)
        sig_n = sig + noise
        mag_n = np.abs(sig_n[..., 0]).astype(np.float32)
        _, _, _, u_n_cm = solver.decode_dispersion_coherent_dual_venc(
            sig_n, mask, mri["venc_low_cm_s"], mri["venc_high_cm_s"]
        )
        cond_specs.append((f"snr_{snr}", (u_n_cm / 100.0).astype(np.float32), mag_n, mask))

    # Primary CFD global reference & per-mask wall references
    cfd_nom = compute_cfd_surface_references_oblique(
        gt, pts_m[mask & (~ndimage.binary_erosion(mask, structure=struct6))],
        d_list=[1.0], sig_list=[1.0], include_higher_order=False
    )
    y_glob = float(cfd_nom["refs_glob"]["d1.0_s1.0"])

    for cname, u_mps, mag_c, m_c in cond_specs:
        ops = compute_mri_wall_operators_oblique(u_mps, mag_c, m_c, pts_m)
        wall = ops["wall"]
        wall_c = wall[sl]
        if cname in ("mask_erode", "mask_dilate"):
            cfd_c = compute_cfd_surface_references_oblique(
                gt, pts_m[wall], d_list=[1.0], sig_list=[1.0], include_higher_order=False
            )
            y_w = cfd_c["refs_wall"]["d1.0_s1.0"].astype(np.float32)
        else:
            y_w = cfd_nom["refs_wall"]["d1.0_s1.0"].astype(np.float32)
        vol = np.stack([
            u_mps[sl][..., 0], u_mps[sl][..., 1], u_mps[sl][..., 2],
            m_c[sl].astype(np.float32), ops["dist_cm"][sl],
        ], axis=0).astype(np.float32)
        conds[cname] = {
            "vol": vol,
            "wall_c": wall_c,
            "y_wall": y_w,
            "fd_glob": float(ops["tau_fd"].mean()),
            "phi_b": float(ops["phi_b"][wall].mean()),
            "w_flux": float(ops["w_flux"][wall].mean()),
            "fd_wall": ops["tau_fd"].astype(np.float32),
            "ns05_wall": ops["tau_ns05"].astype(np.float32),
        }
    return {"subject": subj, "background": bg, "y_glob": y_glob, "conds": conds}


# ---------------------------------------------------------------------------
# 6. SURFACE-AREA-WEIGHTED VS VOXEL-WEIGHTED AGGREGATION ON ALIGNED 130
# ---------------------------------------------------------------------------
def extract_area_weight_one(subj: str) -> dict:
    sdir = RACLETTE_BASE / subj
    mri = source.load_mri_acquisition(sdir / "Data/7p_4DFlow_09.pv")
    sig = mri["signal"]
    mask = mri["mask"]
    mag = np.abs(sig[..., 0]).astype(np.float32)
    pts_m = mri["points_m"]
    _, _, _, u_coh_cm = solver.decode_dispersion_coherent_dual_venc(
        sig, mask, mri["venc_low_cm_s"], mri["venc_high_cm_s"]
    )
    u_coh_mps = (u_coh_cm / 100.0).astype(np.float32)
    ops = compute_mri_wall_operators_oblique(u_coh_mps, mag, mask, pts_m)
    wall = ops["wall"]
    # Local surface-area Jacobian weight for voxel face projection: 1 / max(|n_i|, |n_j|, |n_k|)
    # or equivalently ||n_ijk||_1 (number of exposed face equivalents) / ||n_ijk||_2
    # Standard discrete surface area element per boundary voxel: dA = h^2 / max(|n_x|, |n_y|, |n_z|)
    _, A_mat, _, R_mat, h_vec = get_oblique_basis(pts_m)
    di, dj, dk = np.gradient(ndimage.distance_transform_edt(mask).astype(np.float32), h_vec[0], h_vec[1], h_vec[2])
    n_ijk = np.stack([di, dj, dk], axis=-1)[wall]
    n_ijk = n_ijk / np.maximum(np.linalg.norm(n_ijk, axis=-1, keepdims=True), 1e-8)
    w_area = 1.0 / np.maximum(np.max(np.abs(n_ijk), axis=-1), 0.35)
    w_area = w_area / w_area.sum()
    return {
        "subject": subj,
        "fd_vox": float(ops["tau_fd"].mean()),
        "fd_area": float(np.sum(w_area * ops["tau_fd"])),
        "phi_area": float(np.sum(w_area * ops["phi_b"][wall])),
        "wf_area": float(np.sum(w_area * ops["w_flux"][wall])),
    }


def clopper_pearson_upper(k_err: int, n_calls: int, delta_eff: float) -> float:
    if n_calls == 0:
        return 1.0
    if k_err >= n_calls:
        return 1.0
    return float(stats.beta.ppf(1.0 - delta_eff, k_err + 1, n_calls - k_err))


def main():
    t0 = time.time()
    print("=" * 72, flush=True)
    print("EXP 15: COMPLETE OBLIQUE-ALIGNED RECOMPUTATION (SUPER, MULTIPHASE, UQ)", flush=True)
    print("=" * 72, flush=True)

    # Load aligned 130-aorta global records from exp13
    exp13 = json.loads((RES / "exp13_aligned_classical_and_global.json").read_text())
    recs = exp13["global_records"]
    subjs = [r["subject"] for r in recs]
    bgs = np.array([r["background"] for r in recs])
    uniq_bgs = sorted(set(bgs.tolist()))
    y_glob = np.array([r["y_glob_d1"] for r in recs], dtype=np.float64)
    fd_g = np.array([r["fd_coh"] for r in recs], dtype=np.float64)
    ns_g = np.array([r["ns_phib"] for r in recs], dtype=np.float64)
    ko_g = np.array([r["ko"] for r in recs], dtype=np.float64)
    phi_g = np.array([r["phi_mean"] for r in recs], dtype=np.float64)
    wf_g = np.array([r["wflux_mean"] for r in recs], dtype=np.float64)
    sp_npz = np.load(RES / "aligned_spatial_130.npz", allow_pickle=True)
    subj_vox_all = sp_npz["subject"]
    n_wall = np.array([int(np.sum(subj_vox_all == s)) for s in subjs], dtype=np.float64)
    print(f"Loaded {len(recs)} aligned RACLETTE records across {len(uniq_bgs)} backgrounds.", flush=True)

    # ------------------------------------------------------------------
    # PART A: Full Table S1 (33-bg LOBO) & Table S2 (paired bootstrap)
    # ------------------------------------------------------------------
    print("\n[1/7] Table S1 (33-bg LOBO + 28-bg wins) & Table S2...", flush=True)
    X_fd4 = np.column_stack([fd_g, phi_g, wf_g])
    X_ns4 = np.column_stack([ns_g, phi_g, wf_g])
    X_ko4 = np.column_stack([ko_g, phi_g, wf_g])
    X_sphys = np.column_stack([np.log(np.maximum(fd_g, 1e-4)), phi_g, wf_g])
    X_geom = np.column_stack([phi_g, wf_g, np.log(np.maximum(n_wall, 1.0))])
    X_fd_poly2 = np.column_stack([fd_g, fd_g ** 2, phi_g, wf_g])
    X_ns_poly2 = np.column_stack([ns_g, ns_g ** 2, phi_g, wf_g])

    oof = {k: np.zeros(len(recs), dtype=np.float64) for k in [
        "const", "geom_only", "ko_affine", "affine", "ko_cal4", "cal4",
        "cal4_poly2", "fd_affine", "fd_poly2", "fd_cal4", "s_phys",
    ]}
    for bg in uniq_bgs:
        te = (bgs == bg)
        tr = ~te
        oof["const"][te] = y_glob[tr].mean()
        oof["geom_only"][te] = ridge_pred(X_geom[te], ridge_fit(X_geom[tr], y_glob[tr], 1.0))
        oof["ko_affine"][te] = ridge_pred(ko_g[te, None], ridge_fit(ko_g[tr, None], y_glob[tr], 1e-3))
        oof["affine"][te] = ridge_pred(ns_g[te, None], ridge_fit(ns_g[tr, None], y_glob[tr], 1e-3))
        oof["ko_cal4"][te] = ridge_pred(X_ko4[te], ridge_fit(X_ko4[tr], y_glob[tr], 1.0))
        oof["cal4"][te] = ridge_pred(X_ns4[te], ridge_fit(X_ns4[tr], y_glob[tr], 1.0))
        oof["cal4_poly2"][te] = ridge_pred(X_ns_poly2[te], ridge_fit(X_ns_poly2[tr], y_glob[tr], 1.0))
        oof["fd_affine"][te] = ridge_pred(fd_g[te, None], ridge_fit(fd_g[tr, None], y_glob[tr], 1e-3))
        oof["fd_poly2"][te] = ridge_pred(X_fd_poly2[te], ridge_fit(X_fd_poly2[tr], y_glob[tr], 1.0))
        oof["fd_cal4"][te] = ridge_pred(X_fd4[te], ridge_fit(X_fd4[tr], y_glob[tr], 1.0))
        oof["s_phys"][te] = log_ridge_fit_pred(X_sphys[tr], y_glob[tr], X_sphys[te], lam=1.0)

    oof["fd"] = fd_g
    oof["ko"] = ko_g
    oof["alpha"] = ns_g

    bgs_ge2 = [bg for bg in uniq_bgs if np.sum(bgs == bg) >= 2]
    def bg_wins(mA, mB):
        w = 0
        for bg in bgs_ge2:
            idx_b = (bgs == bg)
            if np.mean(np.abs(oof[mA][idx_b] - y_glob[idx_b])) < np.mean(np.abs(oof[mB][idx_b] - y_glob[idx_b])):
                w += 1
        return f"{w}/{len(bgs_ge2)}"

    table_s1 = {}
    for k in ["fd", "ko", "const", "geom_only", "alpha", "ko_affine", "affine",
              "ko_cal4", "cal4", "cal4_poly2", "fd_affine", "fd_poly2", "fd_cal4", "s_phys"]:
        table_s1[k] = reg_metrics(y_glob, oof[k])
    table_s1["bg_wins"] = {
        "n_bgs_ge2": len(bgs_ge2),
        "ko_cal4_vs_ko": bg_wins("ko_cal4", "ko"),
        "cal4_vs_alpha": bg_wins("cal4", "alpha"),
        "cal4_vs_const": bg_wins("cal4", "const"),
        "s_phys_vs_cal4": bg_wins("s_phys", "cal4"),
        "s_phys_vs_fd": bg_wins("s_phys", "fd"),
        "s_phys_vs_const": bg_wins("s_phys", "const"),
        "s_phys_vs_fd_cal4": bg_wins("s_phys", "fd_cal4"),
        "fd_cal4_vs_cal4": bg_wins("fd_cal4", "cal4"),
    }
    print(f"  S_phys MAE={table_s1['s_phys']['mae']:.3f}, fd_cal4={table_s1['fd_cal4']['mae']:.3f}, "
          f"cal4={table_s1['cal4']['mae']:.3f}, wins(S_phys vs cal4)={table_s1['bg_wins']['s_phys_vs_cal4']}", flush=True)

    # Paired bootstrap CIs on Base LOBO (33-bg clustered)
    table_s2_base = {
        "s_phys_vs_cal4": paired_cluster_boot(np.abs(oof["s_phys"] - y_glob), np.abs(oof["cal4"] - y_glob), bgs),
        "s_phys_vs_fd_affine": paired_cluster_boot(np.abs(oof["s_phys"] - y_glob), np.abs(oof["fd_affine"] - y_glob), bgs),
        "s_phys_vs_fd_cal4": paired_cluster_boot(np.abs(oof["s_phys"] - y_glob), np.abs(oof["fd_cal4"] - y_glob), bgs),
        "fd_cal4_vs_cal4": paired_cluster_boot(np.abs(oof["fd_cal4"] - y_glob), np.abs(oof["cal4"] - y_glob), bgs),
        "fd_cal4_vs_fd_affine": paired_cluster_boot(np.abs(oof["fd_cal4"] - y_glob), np.abs(oof["fd_affine"] - y_glob), bgs),
        "cal4_vs_alpha": paired_cluster_boot(np.abs(oof["cal4"] - y_glob), np.abs(oof["alpha"] - y_glob), bgs),
        "ko_cal4_vs_ko": paired_cluster_boot(np.abs(oof["ko_cal4"] - y_glob), np.abs(oof["ko"] - y_glob), bgs),
    }

    # ------------------------------------------------------------------
    # PART B: SUPER COHORT (n=75, 25 subjects x 1/2/4 mm)
    # ------------------------------------------------------------------
    print("\n[2/7] Recomputing Super cohort (n=75) with oblique_wss.py...", flush=True)
    super_subjs = sorted(p.name for p in RACLETTE_SUPER.iterdir() if p.is_dir() and p.name.startswith("VirtualSubject"))
    with ProcessPoolExecutor(max_workers=16) as ex:
        super_lists = list(ex.map(extract_super_one, super_subjs))
    super_rows = [r for lst in super_lists for r in lst]
    s_subj = np.array([r["subject"] for r in super_rows])
    s_bg = np.array([r["background"] for r in super_rows])
    s_res = np.array([r["resolution"] for r in super_rows])
    s_y = np.array([r["y_glob"] for r in super_rows], dtype=np.float64)
    s_fd = np.array([r["fd"] for r in super_rows], dtype=np.float64)
    s_ns = np.array([r["ns"] for r in super_rows], dtype=np.float64)
    s_ko = np.array([r["ko"] for r in super_rows], dtype=np.float64)
    s_phi = np.array([r["phi_b"] for r in super_rows], dtype=np.float64)
    s_wf = np.array([r["w_flux"] for r in super_rows], dtype=np.float64)
    s_h = np.array([r["h_cm"] for r in super_rows], dtype=np.float64)

    X_s_fd5_log = np.column_stack([np.log(np.maximum(s_fd, 1e-4)), s_phi, s_wf, s_h])
    X_s_fd5_lin = np.column_stack([s_fd, s_phi, s_wf, s_h])
    X_s_ns5_lin = np.column_stack([s_ns, s_phi, s_wf, s_h])
    X_s_ns4_lin = np.column_stack([s_ns, s_phi, s_wf])

    # Evaluate both leave-one-subject-out (25-fold) and leave-one-background-out
    uniq_s_bg = sorted(set(s_bg.tolist()))
    print(f"  Super: {len(super_rows)} rows, {len(set(s_subj))} subjects, {len(uniq_s_bg)} unique backgrounds.", flush=True)

    super_res = {}
    for split_name, grp in [("loso_25subj", s_subj), ("lobo_bg", s_bg)]:
        p_sphys5 = np.zeros(len(super_rows))
        p_fd5 = np.zeros(len(super_rows))
        p_ns5 = np.zeros(len(super_rows))
        p_ns4 = np.zeros(len(super_rows))
        for g in sorted(set(grp.tolist())):
            te = (grp == g)
            tr = ~te
            p_sphys5[te] = log_ridge_fit_pred(X_s_fd5_log[tr], s_y[tr], X_s_fd5_log[te], lam=1.0)
            p_fd5[te] = ridge_pred(X_s_fd5_lin[te], ridge_fit(X_s_fd5_lin[tr], s_y[tr], 1.0))
            p_ns5[te] = ridge_pred(X_s_ns5_lin[te], ridge_fit(X_s_ns5_lin[tr], s_y[tr], 1.0))
            p_ns4[te] = ridge_pred(X_s_ns4_lin[te], ridge_fit(X_s_ns4_lin[tr], s_y[tr], 1.0))
        super_res[split_name] = {
            "n_groups": len(set(grp.tolist())),
            "raw_fd": reg_metrics(s_y, s_fd),
            "raw_ns": reg_metrics(s_y, s_ns),
            "s_phys5_log": reg_metrics(s_y, p_sphys5),
            "fd_cal5_lin": reg_metrics(s_y, p_fd5),
            "cal5_ns_lin": reg_metrics(s_y, p_ns5),
            "cal4_ns_lin": reg_metrics(s_y, p_ns4),
            "ci_sphys5_vs_cal5": paired_cluster_boot(np.abs(p_sphys5 - s_y), np.abs(p_ns5 - s_y), grp),
            "ci_fd5_vs_cal5": paired_cluster_boot(np.abs(p_fd5 - s_y), np.abs(p_ns5 - s_y), grp),
            "ci_cal5_vs_cal4": paired_cluster_boot(np.abs(p_ns5 - s_y), np.abs(p_ns4 - s_y), grp),
            "by_resolution": {
                rn: {
                    "raw_fd_mae": float(np.mean(np.abs(s_fd[s_res == rn] - s_y[s_res == rn]))),
                    "s_phys5_mae": float(np.mean(np.abs(p_sphys5[s_res == rn] - s_y[s_res == rn]))),
                    "cal5_ns_mae": float(np.mean(np.abs(p_ns5[s_res == rn] - s_y[s_res == rn]))),
                } for rn in ["High", "Mid", "Low"]
            },
        }
    print(f"  Super LOBO ({len(uniq_s_bg)} bgs): S_phys5={super_res['lobo_bg']['s_phys5_log']['mae']:.3f} "
          f"(R2={super_res['lobo_bg']['s_phys5_log']['r2']:.3f}), cal5_NS={super_res['lobo_bg']['cal5_ns_lin']['mae']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # PART C: 12-CONFIG REFERENCE SWEEP ON ALL 130 ALIGNED AORTAS
    # ------------------------------------------------------------------
    print("\n[3/7] Running 12-config reference sweep on ALL 130 aligned aortas...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        sweep_list = list(ex.map(extract_sweep_130_one, subjs))
    sweep_by_subj = {d["subject"]: d["refs_glob"] for d in sweep_list}
    cfg_keys = [f"d{d:.1f}_s{s:.1f}" for s in [0.8, 1.0, 1.2] for d in [0.5, 1.0, 1.5, 2.0]]
    prim_y = np.array([sweep_by_subj[s]["d1.0_s1.0"] for s in subjs], dtype=np.float64)

    ratios_per_cfg = {}
    for ck in cfg_keys:
        yc = np.array([sweep_by_subj[s][ck] for s in subjs], dtype=np.float64)
        ratios_per_cfg[ck] = float(np.median(yc / np.maximum(prim_y, 1e-6)))
    s_min_ref = float(min(ratios_per_cfg.values()))
    s_max_ref = float(max(ratios_per_cfg.values()))
    print(f"  130-aorta aligned reference scale set S = [{s_min_ref:.3f}, {s_max_ref:.3f}]", flush=True)

    # Helper: 33-bg Hierarchical Jackknife+ (200 MC reps)
    def run_hier_jackknife_plus(X_mat, y_vec, log_link: bool = True, tau: float = 2.5, alpha: float = 0.10, n_mc: int = 200):
        rng = np.random.default_rng(42)
        bg_indices = [np.where(bgs == bg)[0] for bg in uniq_bgs]
        M = len(uniq_bgs)
        # Also compute deterministic per-aorta LOBO Jackknife+ (33-bg) for per-case triage
        # and MC 1-per-bg Jackknife+ for exact exchangeable coverage
        cov_list, width_list, low_list, def_list, fdp_list = [], [], [], [], []
        for mc in range(n_mc):
            picks = np.array([rng.choice(ii) for ii in bg_indices])
            Xm = X_mat[picks]
            ym = y_vec[picks]
            lo_m = np.zeros(M)
            hi_m = np.zeros(M)
            # Leave-one-out on M exchangeable anatomies
            resid_loo = np.zeros(M)
            preds_loo = np.zeros((M, M))  # preds_loo[j, i] = model trained without j predicting i
            for j in range(M):
                tr = np.arange(M) != j
                if log_link:
                    pj = log_ridge_fit_pred(Xm[tr], ym[tr], Xm, lam=1.0)
                else:
                    pj = ridge_pred(Xm, ridge_fit(Xm[tr], ym[tr], 1.0))
                preds_loo[j] = pj
                resid_loo[j] = abs(ym[j] - pj[j])
            q_idx = int(np.ceil((1.0 - alpha) * (M))) - 1
            q_idx = min(max(q_idx, 0), M - 2)
            for i in range(M):
                others = np.arange(M) != i
                lo_vals = preds_loo[others, i] - resid_loo[others]
                hi_vals = preds_loo[others, i] + resid_loo[others]
                lo_m[i] = float(np.sort(lo_vals)[M - 2 - q_idx])
                hi_m[i] = float(np.sort(hi_vals)[q_idx])
            cov_list.append(float(np.mean((ym >= lo_m) & (ym <= hi_m))))
            width_list.append(float(np.mean(hi_m - lo_m)))
            low_calls = hi_m < tau
            high_calls = lo_m > tau
            deferred = ~(low_calls | high_calls)
            low_list.append(float(np.mean(low_calls)))
            def_list.append(float(np.mean(deferred)))
            if np.any(low_calls):
                fdp_list.append(float(np.mean(ym[low_calls] >= tau)))
        return {
            "coverage": float(np.mean(cov_list)),
            "mean_width": float(np.mean(width_list)),
            "low_call_rate": float(np.mean(low_list)),
            "deferral_rate": float(np.mean(def_list)),
            "emp_fdp": float(np.mean(fdp_list)) if fdp_list else None,
        }

    # Per-aorta 33-bg LOBO conformal intervals (for Table S3 & Joint Envelope)
    def lobo_conformal_per_aorta(X_mat, y_vec, log_link: bool = True, alpha: float = 0.10):
        # Use background-level residuals (mean abs residual per bg) for LOBO quantile
        n = len(y_vec)
        preds = np.zeros(n)
        for bg in uniq_bgs:
            te = (bgs == bg)
            tr = ~te
            if log_link:
                preds[te] = log_ridge_fit_pred(X_mat[tr], y_vec[tr], X_mat[te], lam=1.0)
            else:
                preds[te] = ridge_pred(X_mat[te], ridge_fit(X_mat[tr], y_vec[tr], 1.0))
        # Exact 130-geometry Jackknife+ quantile vs 33-bg quantile
        res = np.abs(y_vec - preds)
        # 33-bg hierarchical quantile (90th percentile of background-level max/mean residual via MC)
        rng = np.random.default_rng(42)
        bg_indices = [np.where(bgs == bg)[0] for bg in uniq_bgs]
        qs = []
        for _ in range(200):
            picks = [rng.choice(ii) for ii in bg_indices]
            r_m = np.sort(res[picks])
            k = min(int(np.ceil((1.0 - alpha) * (len(picks) + 1))) - 1, len(picks) - 1)
            qs.append(r_m[k])
        q_bg = float(np.mean(qs))
        q_geom = float(np.sort(res)[min(int(np.ceil((1.0 - alpha) * (n + 1))) - 1, n - 1)])
        return preds, q_bg, q_geom

    # Table S3: 12-config sweep refitting S_phys per configuration at tau = 2.5 Pa
    tau_triage = 2.5
    p_prim, q_prim_bg, _ = lobo_conformal_per_aorta(X_sphys, prim_y, log_link=True)
    call_prim = np.where(p_prim + q_prim_bg < tau_triage, -1, np.where(p_prim - q_prim_bg > tau_triage, 1, 0))
    table_s3 = []
    for s_val in [0.8, 1.0, 1.2]:
        for d_val in [0.5, 1.0, 1.5, 2.0]:
            ck = f"d{d_val:.1f}_s{s_val:.1f}"
            yc = np.array([sweep_by_subj[s][ck] for s in subjs], dtype=np.float64)
            pc, qc_bg, _ = lobo_conformal_per_aorta(X_sphys, yc, log_link=True)
            lo_c = pc - qc_bg
            hi_c = pc + qc_bg
            low_c = hi_c < tau_triage
            high_c = lo_c > tau_triage
            def_c = ~(low_c | high_c)
            call_c = np.where(low_c, -1, np.where(high_c, 1, 0))
            flips = float(np.mean(call_c != call_prim))
            fdp = float(np.mean(yc[low_c] >= tau_triage)) if np.any(low_c) else None
            table_s3.append({
                "sigma": s_val, "d_mm": d_val, "ratio_vs_prim": ratios_per_cfg[ck],
                "low_calls": int(np.sum(low_c)), "deferral_pct": float(100.0 * np.mean(def_c)),
                "obs_fdp_pct": float(100.0 * fdp) if fdp is not None else None,
                "flips_pct": float(100.0 * flips),
            })

    # ------------------------------------------------------------------
    # PART D: TABLE 7 (CONFORMAL + JOINT ENVELOPE), TABLE S4 (SPLIT CP), TABLE S5 (RANK STABILITY)
    # ------------------------------------------------------------------
    print("\n[4/7] Computing Conformal Jackknife+, Joint Envelope, Split CP, and Rank Stability...", flush=True)
    jk_ns_cal4 = run_hier_jackknife_plus(X_ns4, y_glob, log_link=False, tau=tau_triage)
    jk_sphys = run_hier_jackknife_plus(X_sphys, y_glob, log_link=True, tau=tau_triage)

    # Secondary 130-geometry Jackknife+ for FD Cal4 / S_phys
    p_sphys, q_sphys_bg, q_sphys_geom = lobo_conformal_per_aorta(X_sphys, y_glob, log_link=True)
    lo_geom = np.maximum(0.0, p_sphys - q_sphys_geom)
    hi_geom = p_sphys + q_sphys_geom
    low_geom = hi_geom < tau_triage
    def_geom = ~((hi_geom < tau_triage) | (lo_geom > tau_triage))

    # Joint measurement + reference-scale sensitivity envelope on 33-bg MC
    rng = np.random.default_rng(42)
    bg_indices = [np.where(bgs == bg)[0] for bg in uniq_bgs]
    j_widths, j_lows, j_defs, j_fdps = [], [], [], []
    for _ in range(200):
        picks = np.array([rng.choice(ii) for ii in bg_indices])
        lo_meas = np.maximum(0.0, p_sphys[picks] - q_sphys_bg)
        hi_meas = p_sphys[picks] + q_sphys_bg
        lo_j = lo_meas * s_min_ref
        hi_j = hi_meas * s_max_ref
        j_widths.append(float(np.mean(hi_j - lo_j)))
        lc = hi_j < tau_triage
        hc = lo_j > tau_triage
        j_lows.append(float(np.mean(lc)))
        j_defs.append(float(np.mean(~(lc | hc))))
        if np.any(lc):
            j_fdps.append(float(np.mean(y_glob[picks][lc] >= tau_triage)))

    # Spatial 3D voxel empirical 90% interval on aligned spatial_130
    sp_npz = np.load(RES / "aligned_spatial_130.npz", allow_pickle=True)
    y_vox_all = sp_npz["y"]
    # Use aligned FD + S_phys residuals as conservative spatial baseline width (exp16 will also report 3D C5 voxel width)
    fd_vox_all = sp_npz["X"][:, 0]
    subj_vox_all = sp_npz["subject"]
    sphys_map = {subjs[i]: p_sphys[i] for i in range(len(subjs))}
    fd_scaled_vox = np.zeros_like(y_vox_all)
    for s in subjs:
        m = (subj_vox_all == s)
        fd_scaled_vox[m] = sphys_map[s] * (fd_vox_all[m] / max(float(fd_vox_all[m].mean()), 1e-5))
    q90_vox = float(np.percentile(np.abs(y_vox_all - fd_scaled_vox), 90.0))
    lo_vox = np.maximum(0.0, fd_scaled_vox - q90_vox)
    hi_vox = fd_scaled_vox + q90_vox
    vox_low = hi_vox < tau_triage
    vox_def = ~((hi_vox < tau_triage) | (lo_vox > tau_triage))

    table_7_uq = {
        "s_min_ref": s_min_ref,
        "s_max_ref": s_max_ref,
        "ns_cal4_33bg_jk": jk_ns_cal4,
        "sphys_130geom_sec": {
            "mean_width": float(np.mean(hi_geom - lo_geom)),
            "low_call_rate": float(np.mean(low_geom)),
            "deferral_rate": float(np.mean(def_geom)),
            "emp_fdp": float(np.mean(y_glob[low_geom] >= tau_triage)) if np.any(low_geom) else None,
        },
        "sphys_33bg_jk": jk_sphys,
        "sphys_joint_env": {
            "mean_width": float(np.mean(j_widths)),
            "low_call_rate": float(np.mean(j_lows)),
            "deferral_rate": float(np.mean(j_defs)),
            "emp_fdp": float(np.mean(j_fdps)) if j_fdps else None,
        },
        "spatial_vox_90": {
            "mean_width": float(np.mean(hi_vox - lo_vox)),
            "low_call_rate": float(np.mean(vox_low)),
            "deferral_rate": float(np.mean(vox_def)),
            "emp_fdp": float(np.mean(y_vox_all[vox_low] >= tau_triage)) if np.any(vox_low) else None,
        },
    }

    # Table S4: Split Clopper-Pearson + Bonferroni (G=19, alpha_FDP=0.20, delta=0.10, k_min=24)
    G_grid = 19
    alpha_fdp = 0.20
    delta = 0.10
    delta_eff = delta / G_grid
    k_min = int(np.ceil(np.log(delta_eff) / np.log(1.0 - alpha_fdp)))

    def eval_split_cp(X_mat, y_vec, log_link: bool, n_reps: int = 200):
        rng_cp = np.random.default_rng(123)
        # 2-way split (cal=80, test=50) using OOF predictions
        preds_all, _, _ = lobo_conformal_per_aorta(X_mat, y_vec, log_link=log_link)
        lambdas = np.linspace(1.0, 3.0, G_grid)
        fire_2w, fdp_2w, viol_2w = 0, [], 0
        for _ in range(n_reps):
            perm = rng_cp.permutation(len(y_vec))
            cal, te = perm[:80], perm[80:]
            valid_lams = []
            for lam_c in lambdas:
                calls = preds_all[cal] <= lam_c
                nc = int(np.sum(calls))
                ke = int(np.sum(y_vec[cal][calls] >= tau_triage))
                if nc > 0 and clopper_pearson_upper(ke, nc, delta_eff) <= alpha_fdp:
                    valid_lams.append(lam_c)
            if valid_lams:
                fire_2w += 1
                lam_star = max(valid_lams)
                te_calls = preds_all[te] <= lam_star
                if np.any(te_calls):
                    f = float(np.mean(y_vec[te][te_calls] >= tau_triage))
                    fdp_2w.append(f)
                    if f > alpha_fdp:
                        viol_2w += 1
        # 3-way split geometry-level (46/52/32)
        fire_3w_g, fdp_3w_g = 0, []
        for _ in range(n_reps):
            perm = rng_cp.permutation(len(y_vec))
            tr, cal, te = perm[:46], perm[46:98], perm[98:]
            if log_link:
                p_cal = log_ridge_fit_pred(X_mat[tr], y_vec[tr], X_mat[cal], lam=1.0)
                p_te = log_ridge_fit_pred(X_mat[tr], y_vec[tr], X_mat[te], lam=1.0)
            else:
                b_tr = ridge_fit(X_mat[tr], y_vec[tr], 1.0)
                p_cal = ridge_pred(X_mat[cal], b_tr)
                p_te = ridge_pred(X_mat[te], b_tr)
            valid_lams = []
            for lam_c in lambdas:
                calls = p_cal <= lam_c
                nc = int(np.sum(calls))
                ke = int(np.sum(y_vec[cal][calls] >= tau_triage))
                if nc > 0 and clopper_pearson_upper(ke, nc, delta_eff) <= alpha_fdp:
                    valid_lams.append(lam_c)
            if valid_lams:
                fire_3w_g += 1
                lam_star = max(valid_lams)
                te_calls = p_te <= lam_star
                if np.any(te_calls):
                    fdp_3w_g.append(float(np.mean(y_vec[te][te_calls] >= tau_triage)))
        # 3-way split anatomy-level (1/bg: 12 train / 13 cal / 8 test -> M_cal=13 < k_min=24)
        fire_3w_bg = 0  # Mathematically impossible since M_cal=13 < k_min=24
        return {
            "k_min": k_min,
            "two_way_fire_pct": 100.0 * fire_2w / n_reps,
            "two_way_mean_fdp_pct": float(100.0 * np.mean(fdp_2w)) if fdp_2w else None,
            "two_way_viol_pct": 100.0 * viol_2w / n_reps,
            "three_way_geom_fire_pct": 100.0 * fire_3w_g / n_reps,
            "three_way_geom_fire_cnt": fire_3w_g,
            "three_way_geom_mean_fdp_pct": float(100.0 * np.mean(fdp_3w_g)) if fdp_3w_g else None,
            "three_way_bg_fire_pct": 0.0,
            "three_way_bg_fire_cnt": fire_3w_bg,
        }

    table_s4 = {
        "cal4_ns": eval_split_cp(X_ns4, y_glob, log_link=False),
        "s_phys": eval_split_cp(X_sphys, y_glob, log_link=True),
    }

    # Table S5: Bottom-25% set-composition rank stability under S = [s_min_ref, s_max_ref]
    n_tot = len(y_glob)
    k_q25 = int(np.ceil(0.25 * n_tot))  # 33/130
    nom_set = set(np.argsort(y_glob)[:k_q25].tolist())
    rng_rk = np.random.default_rng(77)
    jacc_lu, flips_lu = [], []
    for _ in range(200):
        s_draw = np.exp(rng_rk.uniform(np.log(s_min_ref), np.log(s_max_ref), size=n_tot))
        cur_set = set(np.argsort(y_glob * s_draw)[:k_q25].tolist())
        jacc_lu.append(len(nom_set & cur_set) / len(nom_set | cur_set))
        flips_lu.append(len(nom_set ^ cur_set))
    # Adversarial worst-case: scale nominal bottom-25% up by s_max_ref, rest down by s_min_ref
    s_adv = np.full(n_tot, s_min_ref)
    for ii in nom_set:
        s_adv[ii] = s_max_ref
    adv_set = set(np.argsort(y_glob * s_adv)[:k_q25].tolist())
    table_s5 = {
        "S_range": [s_min_ref, s_max_ref],
        "k_q25": k_q25,
        "log_uniform_jaccard_mean": float(np.mean(jacc_lu)),
        "log_uniform_jaccard_p5": float(np.percentile(jacc_lu, 5)),
        "log_uniform_flips_mean": float(np.mean(flips_lu)),
        "log_uniform_flips_max": int(np.max(flips_lu)),
        "log_uniform_flip_rate_pct": float(100.0 * np.mean(flips_lu) / n_tot),
        "log_uniform_flip_rate_max_pct": float(100.0 * np.max(flips_lu) / n_tot),
        "adv_jaccard": float(len(nom_set & adv_set) / len(nom_set | adv_set)),
        "adv_overlap": int(len(nom_set & adv_set)),
        "adv_flips": int(len(nom_set ^ adv_set)),
        "adv_flip_rate_pct": float(100.0 * len(nom_set ^ adv_set) / n_tot),
    }

    # ------------------------------------------------------------------
    # PART E: SURFACE-AREA WEIGHTING + REGIONAL MAE STRATIFICATION
    # ------------------------------------------------------------------
    print("\n[5/7] Computing surface-area weighting & regional MAE stratification...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        aw_list = list(ex.map(extract_area_weight_one, subjs))
    fd_vox_arr = np.array([d["fd_vox"] for d in aw_list])
    fd_area_arr = np.array([d["fd_area"] for d in aw_list])
    phi_area_arr = np.array([d["phi_area"] for d in aw_list])
    wf_area_arr = np.array([d["wf_area"] for d in aw_list])
    X_sphys_area = np.column_stack([np.log(np.maximum(fd_area_arr, 1e-4)), phi_area_arr, wf_area_arr])
    p_area = np.zeros(len(subjs))
    for bg in uniq_bgs:
        te = (bgs == bg)
        tr = ~te
        p_area[te] = log_ridge_fit_pred(X_sphys_area[tr], y_glob[tr], X_sphys_area[te], lam=1.0)
    area_agg = {
        "raw_fd_rel_diff_pct": float(100.0 * np.mean(np.abs(fd_area_arr - fd_vox_arr) / np.maximum(fd_vox_arr, 1e-6))),
        "sphys_vox": reg_metrics(y_glob, oof["s_phys"]),
        "sphys_area": reg_metrics(y_glob, p_area),
        "ci_area_minus_vox": paired_cluster_boot(np.abs(p_area - y_glob), np.abs(oof["s_phys"] - y_glob), bgs),
    }

    # Regional stratification (z-tertiles on aligned_base_130_vols.npz: lower desc / mid-thoracic / arch)
    # Using FD+S_phys and Spatial Log-GBR predictions computed on aligned_spatial_130
    vols_npz = np.load(RES / "aligned_base_130_vols.npz", allow_pickle=True)
    z_tertile_all = np.zeros(len(y_vox_all), dtype=np.int32)
    for s in subjs:
        m = (subj_vox_all == s)
        wall_c = vols_npz[f"{s}__wall"].astype(bool)
        zz = np.argwhere(wall_c)[:, 2].astype(np.float64)
        q33, q67 = np.percentile(zz, [33.3, 66.7])
        z_tertile_all[m] = np.where(zz <= q33, 0, np.where(zz <= q67, 1, 2))
    regional_fd_sphys = {
        "lower_desc_mae": float(np.mean(np.abs(fd_scaled_vox[z_tertile_all == 0] - y_vox_all[z_tertile_all == 0]))),
        "mid_thoracic_mae": float(np.mean(np.abs(fd_scaled_vox[z_tertile_all == 1] - y_vox_all[z_tertile_all == 1]))),
        "arch_mae": float(np.mean(np.abs(fd_scaled_vox[z_tertile_all == 2] - y_vox_all[z_tertile_all == 2]))),
    }

    # ------------------------------------------------------------------
    # PART F: 33-BG VENC PERTURBATION + BOX-AVG 4x4x4 + 12-AORTA PERTURBATIONS
    # ------------------------------------------------------------------
    print("\n[6/7] Extracting 33-bg VENC/Box-Avg & 12-aorta perturbation volumes...", flush=True)
    rep_33 = []
    seen_bg = set()
    for r in recs:
        if r["background"] not in seen_bg:
            seen_bg.add(r["background"])
            rep_33.append((r["subject"], r["background"]))

    with ProcessPoolExecutor(max_workers=16) as ex:
        vb_list = list(ex.map(extract_venc_and_boxavg_one, rep_33))

    def eval_venc_mode(key_g, key_w):
        yg = np.array([d["y_glob"] for d in vb_list])
        pg = np.array([d[key_g] for d in vb_list])
        maes_s, rhos_s, dices_s, aucs_s = [], [], [], []
        for d in vb_list:
            yw, pw = d["y_wall"], d[key_w]
            maes_s.append(float(np.mean(np.abs(pw - yw))))
            rhos_s.append(float(stats.spearmanr(yw, pw)[0]))
            q_t = yw <= np.percentile(yw, 25)
            q_p = pw <= np.percentile(pw, 25)
            dices_s.append(float(2 * np.sum(q_t & q_p) / max(np.sum(q_t) + np.sum(q_p), 1)))
            aucs_s.append(fast_auroc(q_t.astype(int), -pw))
        return {
            "glob_mae": float(np.mean(np.abs(pg - yg))),
            "glob_rho": float(stats.spearmanr(yg, pg)[0]),
            "spat_mae": float(np.mean(maes_s)),
            "spat_rho": float(np.mean(rhos_s)),
            "spat_dice": float(np.mean(dices_s)),
            "spat_auroc": float(np.mean(aucs_s)),
        }

    venc_33 = {
        "dual_venc": eval_venc_mode("dual_fd_glob", "dual_fd_wall"),
        "single_high_450": eval_venc_mode("high_fd_glob", "high_fd_wall"),
        "single_low_150": eval_venc_mode("low_fd_glob", "low_fd_wall"),
        "box_avg_05h_ns_auroc": eval_venc_mode("dual_fd_glob", "box_ns05_wall")["spat_auroc"],
        "dual_05h_ns_auroc": eval_venc_mode("dual_fd_glob", "dual_ns05_wall")["spat_auroc"],
    }

    # Save aligned_boxavg_33bg.npz for exp16 neural evaluation
    box_save = {"subjects": np.array([d["subject"] for d in vb_list]), "backgrounds": np.array([d["background"] for d in vb_list])}
    for d in vb_list:
        s = d["subject"]
        box_save[f"{s}_vol"] = d["vol_box"]
        box_save[f"{s}_wall"] = d["wall_c"]
        box_save[f"{s}_y"] = d["y_wall"]
        box_save[f"{s}_ns05"] = d["box_ns05_wall"]
        box_save[f"{s}_fd"] = d["box_fd_wall"]
    np.savez_compressed(RES / "aligned_boxavg_33bg.npz", **box_save)

    # 12 unseen-background aortas (first 12 of rep_33)
    rep_12 = [(s, b, i) for i, (s, b) in enumerate(rep_33[:12])]
    with ProcessPoolExecutor(max_workers=12) as ex:
        pert_list = list(ex.map(extract_perturb_12_one, rep_12))
    pert_save = {
        "subjects": np.array([d["subject"] for d in pert_list]),
        "backgrounds": np.array([d["background"] for d in pert_list]),
        "y_glob": np.array([d["y_glob"] for d in pert_list], dtype=np.float32),
    }
    for d in pert_list:
        s = d["subject"]
        for cname, cd in d["conds"].items():
            pert_save[f"{s}_{cname}_vol"] = cd["vol"]
            pert_save[f"{s}_{cname}_wall"] = cd["wall_c"]
            pert_save[f"{s}_{cname}_y"] = cd["y_wall"]
            pert_save[f"{s}_{cname}_meta"] = np.array([cd["fd_glob"], cd["phi_b"], cd["w_flux"]], dtype=np.float32)
            pert_save[f"{s}_{cname}_fd"] = cd["fd_wall"]
            pert_save[f"{s}_{cname}_ns05"] = cd["ns05_wall"]
    np.savez_compressed(RES / "aligned_perturb_12.npz", **pert_save)

    # ------------------------------------------------------------------
    # PART G: FULL-CYCLE MULTIPHASE (33 bgs x 13 phases = 429 volumes)
    # ------------------------------------------------------------------
    print("\n[7/7] Extracting oblique-aligned full-cycle TAWSS/OSI (33 bgs x 13 phases = 429 vols)...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        mp_list = list(ex.map(extract_multiphase_bg, rep_33))

    w_pt = periodic_trapezoidal_weights()
    w_unif = np.full(len(PHASES_13), 1.0 / len(PHASES_13))

    # Build global 33 x 13 arrays
    M33 = len(mp_list)
    T13 = len(PHASES_13)
    Y_mp = np.zeros((M33, T13))
    FD_mp = np.zeros((M33, T13))
    NS_mp = np.zeros((M33, T13))
    PHI_mp = np.zeros((M33, T13))
    WF_mp = np.zeros((M33, T13))
    for i, d in enumerate(mp_list):
        for k, r in enumerate(d["phase_recs"]):
            Y_mp[i, k] = r["y_glob"]
            FD_mp[i, k] = r["fd"]
            NS_mp[i, k] = r["ns"]
            PHI_mp[i, k] = r["phi_b"]
            WF_mp[i, k] = r["w_flux"]

    # Periodic trapezoidal vs uniform TAWSS reference
    tawss_pt_ref = Y_mp @ w_pt
    tawss_unif_ref = Y_mp @ w_unif
    quad_diff_pct = float(100.0 * (tawss_unif_ref.mean() - tawss_pt_ref.mean()) / tawss_pt_ref.mean())

    # Diastolic phases: phases >= 13 (indices 7..12) plus phase 0 (index 0) -> standard diastole: phases 15,17,19,21,23 (indices 8..12)
    dia_idx = [i for i, ph in enumerate(PHASES_13) if ph >= 15]
    peak_k = PHASES_13.index(9)

    # 33-fold LOBO global cycle predictions
    preds_mp = {k: np.zeros((M33, T13)) for k in ["raw_fd", "raw_ns", "peak_lin", "peak_log", "full_lin", "full_log"]}
    preds_mp["raw_fd"] = FD_mp.copy()
    preds_mp["raw_ns"] = NS_mp.copy()

    for i in range(M33):
        tr = np.arange(M33) != i
        # Peak-only training on phase 9
        X_pk_lin_tr = np.column_stack([FD_mp[tr, peak_k], PHI_mp[tr, peak_k], WF_mp[tr, peak_k]])
        X_pk_log_tr = np.column_stack([np.log(np.maximum(FD_mp[tr, peak_k], 1e-4)), PHI_mp[tr, peak_k], WF_mp[tr, peak_k]])
        y_pk_tr = Y_mp[tr, peak_k]

        # Full-cycle training on all 13 phases of training backgrounds
        X_fl_lin_tr = np.column_stack([FD_mp[tr].ravel(), PHI_mp[tr].ravel(), WF_mp[tr].ravel()])
        X_fl_log_tr = np.column_stack([np.log(np.maximum(FD_mp[tr].ravel(), 1e-4)), PHI_mp[tr].ravel(), WF_mp[tr].ravel()])
        y_fl_tr = Y_mp[tr].ravel()

        X_te_lin = np.column_stack([FD_mp[i], PHI_mp[i], WF_mp[i]])
        X_te_log = np.column_stack([np.log(np.maximum(FD_mp[i], 1e-4)), PHI_mp[i], WF_mp[i]])

        preds_mp["peak_lin"][i] = ridge_pred(X_te_lin, ridge_fit(X_pk_lin_tr, y_pk_tr, 1.0))
        preds_mp["peak_log"][i] = log_ridge_fit_pred(X_pk_log_tr, y_pk_tr, X_te_log, lam=1.0)
        preds_mp["full_lin"][i] = ridge_pred(X_te_lin, ridge_fit(X_fl_lin_tr, y_fl_tr, 1.0))
        preds_mp["full_log"][i] = log_ridge_fit_pred(X_fl_log_tr, y_fl_tr, X_te_log, lam=1.0)

    cycle_table = {}
    for k, P in preds_mp.items():
        tawss_p = P @ w_pt
        cycle_table[k] = {
            "cycle_mae": float(np.mean(np.abs(P - Y_mp))),
            "dia_mae": float(np.mean(np.abs(P[:, dia_idx] - Y_mp[:, dia_idx]))),
            "dia_neg_pct": float(100.0 * np.mean(P[:, dia_idx] < 0.0)),
            "tawss_mae": float(np.mean(np.abs(tawss_p - tawss_pt_ref))),
            "tawss_rho": float(stats.spearmanr(tawss_pt_ref, tawss_p)[0]),
            "mean_waveform": P.mean(axis=0).tolist(),
        }

    # Vectorial OSI from oblique-aligned 2mm FD
    osi_maes, osi_aucs, osi_dices = [], [], []
    for d in mp_list:
        of, oc = d["osi_fd"], d["osi_cfd"]
        osi_maes.append(float(np.mean(np.abs(of - oc))))
        ht = oc >= np.percentile(oc, 75)
        hp = of >= np.percentile(of, 75)
        osi_dices.append(float(2 * np.sum(ht & hp) / max(np.sum(ht) + np.sum(hp), 1)))
        osi_aucs.append(fast_auroc(ht.astype(int), of))
    osi_summary = {
        "mae": float(np.mean(osi_maes)),
        "high_osi_q25_auroc": float(np.mean(osi_aucs)),
        "high_osi_q25_dice": float(np.mean(osi_dices)),
    }

    # Save 429 aligned multiphase volumes for exp16 3D spatial TAWSS
    mp_save = {
        "subjects": np.array([d["subject"] for d in mp_list]),
        "backgrounds": np.array([d["background"] for d in mp_list]),
        "phases": np.array(PHASES_13, dtype=np.int32),
        "w_pt": w_pt.astype(np.float32),
        "S_full_log": preds_mp["full_log"].astype(np.float32),
    }
    for d in mp_list:
        s = d["subject"]
        mp_save[f"{s}_wall"] = d["wall_c"]
        mp_save[f"{s}_vols"] = d["vols_5ch"]
        mp_save[f"{s}_y"] = d["y_walls"]
        mp_save[f"{s}_fd"] = d["fd_walls"]
        mp_save[f"{s}_ns05"] = d["ns05_walls"]
    np.savez_compressed(RES / "aligned_multiphase_33bg_429.npz", **mp_save)

    out = {
        "table_s1_33bg_lobo": table_s1,
        "table_s2_base_boot": table_s2_base,
        "super_75_aligned": super_res,
        "table_s3_12cfg_130aortas": table_s3,
        "table_7_uq_triage": table_7_uq,
        "table_s4_split_cp": table_s4,
        "table_s5_rank_stability": table_s5,
        "surface_area_aggregation": area_agg,
        "regional_mae_fd_sphys": regional_fd_sphys,
        "venc_33bg_aligned": venc_33,
        "full_cycle_33bg_aligned": {
            "phases": PHASES_13,
            "w_pt": w_pt.tolist(),
            "cfd_mean_waveform": Y_mp.mean(axis=0).tolist(),
            "tawss_unif_mean": float(tawss_unif_ref.mean()),
            "tawss_pt_mean": float(tawss_pt_ref.mean()),
            "quad_rel_diff_pct": quad_diff_pct,
            "models": cycle_table,
            "osi_fd_aligned": osi_summary,
        },
        "elapsed_s": float(time.time() - t0),
    }
    (RES / "exp15_aligned_super_multiphase_uq_triage.json").write_text(json.dumps(out, indent=2))
    print(f"\nDONE exp15 in {time.time() - t0:.1f}s!", flush=True)
    print(f"  TAWSS unif={tawss_unif_ref.mean():.3f} vs pt={tawss_pt_ref.mean():.3f} ({quad_diff_pct:+.2f}%)", flush=True)
    print(f"  Full-cycle Log-Pos: cycle MAE={cycle_table['full_log']['cycle_mae']:.3f}, "
          f"dia MAE={cycle_table['full_log']['dia_mae']:.3f} (0%<0), TAWSS MAE={cycle_table['full_log']['tawss_mae']:.3f}", flush=True)
    print(f"  JK+ Meas-only: width={jk_sphys['mean_width']:.3f}, cov={jk_sphys['coverage']:.3f}, "
          f"def={100*jk_sphys['deferral_rate']:.1f}% | Joint env: width={table_7_uq['sphys_joint_env']['mean_width']:.3f}, "
          f"def={100*table_7_uq['sphys_joint_env']['deferral_rate']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
