"""Exp 12 (Final Pre-Submission Reference Robustness & Higher-Order Wall-Gradient Audit):
  1. Spatial 12-Configuration Reference-Construction Sweep (M = 33 independent backgrounds):
     - Evaluates all 12 admissible 0.5 mm RACLETTE surface reference configurations
       (d in {0.5, 1.0, 1.5, 2.0} mm x sigma in {0.8, 1.0, 1.2} voxels), projected onto
       the exact same MRI wall voxels (anatomically aligned 8-NN).
     - Quantifies reference-to-reference global scale variation (s_min..s_max) AND
       spatial stability (per-aorta Spearman rho, Q25 Dice, Q25 AUROC with 33-bg CIs).
     - Evaluates held-out DRA-WSS C5 (3-seed ensemble), Raw FD, and Const-0.5h No-Slip
       against ALL 12 spatial references without retraining to test whether the central
       hypothesis (distinct recoverability of spatial patterns vs. physical scale)
       survives reference-construction changes.

  2. Higher-Order Physical Wall-Gradient Reference Reconstruction on RACLETTE (M = 33):
     - Reconstructs a 2nd-order 2-point inward parabolic CFD wall-gradient reference
       (d1 = 0.5 mm, d2 = 1.0 mm, u(0) = 0: tau = mu * (4*u_tan(0.5) - u_tan(1.0)) / 1.0 mm)
       and a 3D strain-rate traction reference (mu * [(grad u + grad u^T) n]_tan at 0.5 mm)
       on the 0.5 mm CFD isosurface across all 33 independent anatomical backgrounds.
     - Compares both against the primary 1st-order d = 1.0 mm inward-sampling reference
       (global scale ratio, spatial rho, Q25 AUROC, Q25 Dice, and DRA-WSS C5 vs. Raw FD
       vs. Const-0.5h NS evaluation against the 2nd-order parabolic reference).

Run from repo root:
    python scripts/run_exp12_reference_sweep.py
        methodology/wss_v5_final/exp12_spatial_reference_robustness.py
"""
from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage, stats
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from drawss.config import FLOWMRI_ROOT, RACLETTE_BASE, RACLETTE_SUPER, RESULTS_DIR as RES, VMR_NPZ
CKPT_DIR = RES / "exp5_ckpt"
sys.path.insert(0, str(REPO))

from drawss import io_raclette as source  # noqa: E402
from drawss.metrics import MU, SEEDS, clustered_paired_bootstrap, per_aorta_metrics
from drawss.models import train_wssnet_cl_worker

DS_MM = [0.5, 1.0, 1.5, 2.0]
SIGMAS = [0.8, 1.0, 1.2]


def boot_ci(vals: list[float] | np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": round(float(arr.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def paired_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42) -> dict:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "significant": bool(lo > 0 or hi < 0),
    }


def extract_surface_and_refs_one(subj: str):
    """For one RACLETTE subject, compute all 12 (d, sigma) references + 2nd-order parabolic
    and 3D strain-rate references mapped onto exact aligned MRI wall voxels (8-NN)."""
    sdir = RACLETTE_BASE / subj
    gt = source.load_cfd_ground_truth(sdir / "GroundTruth/aorta_36.pv")
    mri = source.load_mri_acquisition(sdir / "Data/7p_4DFlow_09.pv")

    mask_gt = gt["mask"].astype(np.float32)
    U_gt = (gt["U_cm_s"] / 100.0).astype(np.float32)  # m/s
    sp_gt = np.asarray(gt["spacing_m"], dtype=np.float64)
    p0 = gt["points_m"][0, 0, 0]
    # Exact affine basis from gt["points_m"] (oblique grid!)
    e0 = gt["points_m"][1, 0, 0] - p0
    e1 = gt["points_m"][0, 1, 0] - p0
    e2 = gt["points_m"][0, 0, 1] - p0
    A_mat = np.column_stack([e0, e1, e2])  # world = p0 + A_mat @ ijk

    # MRI wall voxel world coordinates
    mask_mri = mri["mask"]
    wall_mri = mask_mri & (~ndimage.binary_erosion(mask_mri))
    idx_m = np.argwhere(mask_mri)
    lo = np.maximum(idx_m.min(0) - 2, 0)
    hi = np.minimum(idx_m.max(0) + 3, mask_mri.shape)
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))
    wall_c = wall_mri[sl]
    wall_pts_m = mri["points_m"][sl][wall_c]

    # Precompute 3D velocity gradient tensor in world coordinates for strain-rate reference
    # grad_ijk U (N_x, N_y, N_z, 3_comp, 3_axis) -> only needed at surface points via finite diff
    inv_A = np.linalg.inv(A_mat)

    def sample_u(ijk_pts: np.ndarray) -> np.ndarray:
        coords = ijk_pts.T  # (3, M)
        return np.column_stack([
            map_coordinates(U_gt[..., c], coords, order=1, mode="nearest") for c in range(3)
        ])

    refs_wall = {}
    refs_glob = {}
    parab_wall = None
    parab_glob = None
    strain_wall = None
    strain_glob = None

    for sig in SIGMAS:
        sm = gaussian_filter(mask_gt, sigma=sig)
        verts, faces, _, _ = marching_cubes(sm, level=0.5)
        # Triangle centers & area-weighted normals in world coordinates
        v_world = p0[None, :] + verts @ A_mat.T
        p_tri = v_world[faces].mean(axis=1)  # (F, 3)
        ijk_tri = verts[faces].mean(axis=1)  # (F, 3)
        ab = v_world[faces[:, 1]] - v_world[faces[:, 0]]
        ac = v_world[faces[:, 2]] - v_world[faces[:, 0]]
        cross = np.cross(ab, ac)
        area = 0.5 * np.linalg.norm(cross, axis=1)
        n_w = cross / np.maximum(2.0 * area[:, None], 1e-12)

        # Orient normals inward toward higher-speed lumen (check +/- 1.0 mm)
        dn_ijk_1mm = (0.001 * n_w) @ inv_A.T
        u_plus = np.linalg.norm(sample_u(ijk_tri + dn_ijk_1mm), axis=1)
        u_minus = np.linalg.norm(sample_u(ijk_tri - dn_ijk_1mm), axis=1)
        flip = u_minus > u_plus
        n_w[flip] *= -1.0

        # Map MRI wall voxels to 8-NN triangles
        tree = cKDTree(p_tri)
        _, nn = tree.query(wall_pts_m, k=8)

        u_at_d = {}
        for d_mm in DS_MM:
            d_m = d_mm * 1e-3
            dn_ijk = (d_m * n_w) @ inv_A.T
            u_s = sample_u(ijk_tri + dn_ijk)
            u_tan = u_s - np.sum(u_s * n_w, axis=1, keepdims=True) * n_w
            u_at_d[d_mm] = np.linalg.norm(u_tan, axis=1)
            tau_tri = (MU / d_m) * u_at_d[d_mm]
            key = f"d{d_mm:.1f}_s{sig:.1f}"
            refs_glob[key] = float(np.sum(area * tau_tri) / np.maximum(np.sum(area), 1e-12))
            refs_wall[key] = tau_tri[nn].mean(axis=1).astype(np.float32)

        # For primary sigma=1.0, also compute 2nd-order parabolic (d1=0.5, d2=1.0 mm) & 3D strain-rate traction
        if abs(sig - 1.0) < 1e-6:
            # 2-point inward parabolic with u(0)=0: u(d) = a*d + b*d^2 => a = (4*u(d1) - u(2*d1)) / (2*d1)
            d1_m = 0.0005
            tau_parab = MU * np.maximum(0.0, (4.0 * u_at_d[0.5] - u_at_d[1.0]) / (2.0 * d1_m))
            parab_glob = float(np.sum(area * tau_parab) / np.maximum(np.sum(area), 1e-12))
            parab_wall = tau_parab[nn].mean(axis=1).astype(np.float32)

            # 3D strain-rate traction mu * [(grad u + grad u^T) n]_tan evaluated at 0.5 mm inward
            eps = 0.0005  # 0.5 mm central diff step in world coords
            base_ijk = ijk_tri + ((0.0005 * n_w) @ inv_A.T)
            grad_u = np.zeros((len(p_tri), 3, 3), dtype=np.float64)
            eye3 = np.eye(3)
            for ax_w in range(3):
                step_ijk = (eps * eye3[ax_w]) @ inv_A.T
                up = sample_u(base_ijk + step_ijk[None, :])
                um = sample_u(base_ijk - step_ijk[None, :])
                grad_u[:, :, ax_w] = (up - um) / (2.0 * eps)
            sym_g = grad_u + np.transpose(grad_u, (0, 2, 1))
            trac = MU * np.einsum("fij,fj->fi", sym_g, n_w)
            trac_tan = trac - np.sum(trac * n_w, axis=1, keepdims=True) * n_w
            tau_strain = np.linalg.norm(trac_tan, axis=1)
            strain_glob = float(np.sum(area * tau_strain) / np.maximum(np.sum(area), 1e-12))
            strain_wall = tau_strain[nn].mean(axis=1).astype(np.float32)

    return subj, refs_glob, refs_wall, parab_glob, parab_wall, strain_glob, strain_wall


def main():
    t0 = time.time()
    npz_v = np.load(REPO / "methodology/wss_v3_media/results/wssnet_base_130_vols.npz", allow_pickle=True)
    subjs = list(npz_v["subjects"])
    bgs = list(npz_v["backgrounds"])
    rep_subjs, seen = [], set()
    for s, b in zip(subjs, bgs):
        if b not in seen:
            seen.add(b)
            rep_subjs.append(s)

    # Load 3-seed out-of-fold C5 predictions for rep_subjs from exp5_ckpt
    c5_preds = {s: [] for s in rep_subjs}
    for sd in SEEDS:
        fp = {}
        for fi in range(11):
            with (CKPT_DIR / f"C5_full_direct_topo__s{sd}__f{fi}.pkl").open("rb") as f:
                _, _, _, pr, _, _ = pickle.load(f)
            fp.update(pr)
        for s in rep_subjs:
            p = fp[s]
            c5_preds[s].append(p / max(float(p.mean()), 1e-5))
    c5_ens = {s: np.mean(c5_preds[s], axis=0) for s in rep_subjs}

    # Classical operators on rep_subjs
    fd_map, ns05_map = {}, {}
    for s in rep_subjs:
        vol = npz_v[f"{s}__vol"]
        wall = npz_v[f"{s}__wall"].astype(bool)
        fd_v, ns_v = compute_classical_from_vol(np.transpose(vol[:3], (1, 2, 3, 0)), vol[3] > 0.5, wall, sp_m=0.002)
        fd_map[s], ns05_map[s] = fd_v, ns_v

    print(f"Extracting 12-config spatial references + 2nd-order parabolic & strain-rate across {len(rep_subjs)} independent backgrounds...", flush=True)
    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as ex:
        res_list = list(ex.map(extract_surface_and_refs_one, rep_subjs))

    all_refs_glob = {r[0]: r[1] for r in res_list}
    all_refs_wall = {r[0]: r[2] for r in res_list}
    parab_glob = {r[0]: r[3] for r in res_list}
    parab_wall = {r[0]: r[4] for r in res_list}
    strain_glob = {r[0]: r[5] for r in res_list}
    strain_wall = {r[0]: r[6] for r in res_list}

    prim_key = "d1.0_s1.0"
    cfg_keys = [f"d{d:.1f}_s{sig:.1f}" for d in DS_MM for sig in SIGMAS]

    # 1. Reference-to-reference spatial stability & estimator survival across all 12 configs
    sweep_summary = {}
    for ck in cfg_keys:
        scale_ratios = [all_refs_glob[s][ck] / max(all_refs_glob[s][prim_key], 1e-6) for s in rep_subjs]
        ref_rhos, ref_aucs, ref_dices = [], [], []
        c5_aucs, fd_aucs, ns_aucs, c5_rhos, fd_rhos = [], [], [], [], []
        for s in rep_subjs:
            yp = all_refs_wall[s][prim_key]
            yc = all_refs_wall[s][ck]
            mr = per_aorta_metrics(yp, yc)
            ref_rhos.append(mr["spearman_rho"]); ref_aucs.append(mr["q25_auroc"]); ref_dices.append(mr["q25_dice"])
            m5 = per_aorta_metrics(yc, c5_ens[s])
            mf = per_aorta_metrics(yc, fd_map[s])
            mn = per_aorta_metrics(yc, ns05_map[s])
            c5_aucs.append(m5["q25_auroc"]); fd_aucs.append(mf["q25_auroc"]); ns_aucs.append(mn["q25_auroc"])
            c5_rhos.append(m5["spearman_rho"]); fd_rhos.append(mf["spearman_rho"])

        sweep_summary[ck] = {
            "global_scale_ratio_vs_primary": boot_ci(scale_ratios),
            "ref_vs_primary_spatial_rho": boot_ci(ref_rhos),
            "ref_vs_primary_q25_auroc": boot_ci(ref_aucs),
            "ref_vs_primary_q25_dice": boot_ci(ref_dices),
            "C5_q25_auroc": boot_ci(c5_aucs),
            "RawFD_q25_auroc": boot_ci(fd_aucs),
            "Const05hNS_q25_auroc": boot_ci(ns_aucs),
            "C5_minus_RawFD_auroc": paired_ci(c5_aucs, fd_aucs),
            "C5_minus_Const05hNS_auroc": paired_ci(c5_aucs, ns_aucs),
            "C5_spearman_rho": boot_ci(c5_rhos),
            "RawFD_spearman_rho": boot_ci(fd_rhos),
        }
        ss = sweep_summary[ck]
        print(f"  {ck:10s} | scale={ss['global_scale_ratio_vs_primary']['mean']:.3f}x | "
              f"ref-vs-prim rho={ss['ref_vs_primary_spatial_rho']['mean']:.3f}, Dice={ss['ref_vs_primary_q25_dice']['mean']:.3f}, AUC={ss['ref_vs_primary_q25_auroc']['mean']:.3f} | "
              f"C5 AUC={ss['C5_q25_auroc']['mean']:.3f} vs FD={ss['RawFD_q25_auroc']['mean']:.3f} (d={ss['C5_minus_RawFD_auroc']['diff']:+.3f}{'*' if ss['C5_minus_RawFD_auroc']['significant'] else ''})", flush=True)

    # 2. Higher-order 2-point parabolic & 3D strain-rate CFD references vs primary d=1.0 mm
    ho_summary = {}
    for name, gdict, wdict in [
        ("parabolic_2pt_cfd_0.5_1.0mm", parab_glob, parab_wall),
        ("strain_rate_3d_cfd_0.5mm", strain_glob, strain_wall),
    ]:
        s_rat = [gdict[s] / max(all_refs_glob[s][prim_key], 1e-6) for s in rep_subjs]
        g_rho = float(stats.spearmanr([all_refs_glob[s][prim_key] for s in rep_subjs], [gdict[s] for s in rep_subjs])[0])
        r_rho, r_auc, r_dice = [], [], []
        c5_a, fd_a, ns_a, c5_r, fd_r = [], [], [], [], []
        for s in rep_subjs:
            yp = all_refs_wall[s][prim_key]
            yh = wdict[s]
            mr = per_aorta_metrics(yp, yh)
            r_rho.append(mr["spearman_rho"]); r_auc.append(mr["q25_auroc"]); r_dice.append(mr["q25_dice"])
            m5 = per_aorta_metrics(yh, c5_ens[s])
            mf = per_aorta_metrics(yh, fd_map[s])
            mn = per_aorta_metrics(yh, ns05_map[s])
            c5_a.append(m5["q25_auroc"]); fd_a.append(mf["q25_auroc"]); ns_a.append(mn["q25_auroc"])
            c5_r.append(m5["spearman_rho"]); fd_r.append(mf["spearman_rho"])
        ho_summary[name] = {
            "global_scale_ratio_vs_primary": boot_ci(s_rat),
            "global_cohort_spearman_vs_primary": round(g_rho, 4),
            "spatial_rho_vs_primary": boot_ci(r_rho),
            "spatial_q25_auroc_vs_primary": boot_ci(r_auc),
            "spatial_q25_dice_vs_primary": boot_ci(r_dice),
            "C5_q25_auroc": boot_ci(c5_a),
            "RawFD_q25_auroc": boot_ci(fd_a),
            "Const05hNS_q25_auroc": boot_ci(ns_a),
            "C5_minus_RawFD_auroc": paired_ci(c5_a, fd_a),
            "C5_minus_Const05hNS_auroc": paired_ci(c5_a, ns_a),
            "C5_spearman_rho": boot_ci(c5_r),
            "RawFD_spearman_rho": boot_ci(fd_r),
        }
        hs = ho_summary[name]
        print(f"\n  [{name}] scale={hs['global_scale_ratio_vs_primary']['mean']:.3f}x (glob rho={g_rho:.3f}) | "
              f"spat vs prim: rho={hs['spatial_rho_vs_primary']['mean']:.3f}, AUC={hs['spatial_q25_auroc_vs_primary']['mean']:.3f}, Dice={hs['spatial_q25_dice_vs_primary']['mean']:.3f} | "
              f"C5 AUC={hs['C5_q25_auroc']['mean']:.3f} vs FD={hs['RawFD_q25_auroc']['mean']:.3f} (d={hs['C5_minus_RawFD_auroc']['diff']:+.3f}{'*' if hs['C5_minus_RawFD_auroc']['significant'] else ''}) "
              f"vs NS={hs['Const05hNS_q25_auroc']['mean']:.3f}", flush=True)

    out = {
        "n_independent_backgrounds": len(rep_subjs),
        "spatial_12config_reference_sweep": sweep_summary,
        "higher_order_cfd_references": ho_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = RES / "exp12_spatial_reference_robustness.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_p} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
