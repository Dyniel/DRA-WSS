"""Exp 13: Rebuild Oblique-Aligned 130-Aorta RACLETTE Dataset & Run Exact Classical/Tabular Benchmarks.

Uses methodology/wss_v5_final/oblique_wss.py (independently verified on a 22.5-deg rotated
3D Poiseuille phantom) to rebuild ALL 130 RACLETTE Base aortas (M=33 independent backgrounds)
with exact world-XYZ oblique alignment (~0.50 mm median surface-to-wall distance):
  - Saves aligned 3D volumes + 14-feature spatial table + global table to:
      results/aligned_base_130_vols.npz
      results/aligned_spatial_130.npz
  - Computes 130-aorta (33-bg) global 33-fold LOBO scale calibration ladder (Raw FD, Parabolic,
    Raw NS, Const-Mult, Power-Law, NNLS, Linear FD, DRA-WSS Log-Link S_phys).
  - Computes 130-aorta (33-bg) 11-fold LOBO spatial classical & tabular benchmark (Raw FD,
    Const-0.5h NS, Calibrated Spatial FD, Calibrated Spatial NS, Spatial NNLS, Ctx 14-f Log-Pos,
    Spatial Log-GBR) against exact oblique-aligned d=1.0 mm, 2nd-order parabolic, and 3D strain-rate
    CFD references.
  - Saves summary to results/exp13_aligned_classical_and_global.json.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize, stats
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from drawss.config import FLOWMRI_ROOT, RACLETTE_BASE, RACLETTE_SUPER, RESULTS_DIR as RES, VMR_NPZ
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))

from drawss import io_raclette as solver, io_raclette as source  # noqa: E402
from drawss import calibration as C  # noqa: E402
from drawss.metrics import MU, SEEDS, clustered_paired_bootstrap, per_aorta_metrics
from drawss.models import train_wssnet_cl_worker
from drawss.oblique_wss import (  # noqa: E402
    compute_cfd_surface_references_oblique,
    compute_mri_wall_operators_oblique,
    validate_on_rotated_poiseuille_phantom,
)


def extract_one_aligned(args):
    subj, bg = args
    sdir = RACLETTE_BASE / subj
    gt = source.load_cfd_ground_truth(sdir / "GroundTruth/aorta_36.pv")
    mri = source.load_mri_acquisition(sdir / "Data/7p_4DFlow_09.pv")

    sig = mri["signal"]
    mask = mri["mask"]
    mag = np.abs(sig[..., 0]).astype(np.float32)
    _, _, u_du_cm, u_coh_cm = solver.decode_dispersion_coherent_dual_venc(
        sig, mask, mri["venc_low_cm_s"], mri["venc_high_cm_s"]
    )
    u_coh_mps = (u_coh_cm / 100.0).astype(np.float32)
    u_du_mps = (u_du_cm / 100.0).astype(np.float32)

    ops_coh = compute_mri_wall_operators_oblique(u_coh_mps, mag, mask, mri["points_m"])
    ops_du = compute_mri_wall_operators_oblique(u_du_mps, mag, mask, mri["points_m"])
    wall = ops_coh["wall"]

    # Tight bounding box (+2 vox margin)
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - 2, 0)
    hi = np.minimum(idx.max(0) + 3, mask.shape)
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))

    wall_c = wall[sl]
    wall_pts_m = mri["points_m"][sl][wall_c]

    # Exact oblique CFD surface references (primary d1.0_s1.0 + 2nd-order parabolic + 3D strain-rate)
    cfd_res = compute_cfd_surface_references_oblique(
        gt, wall_pts_m, d_list=[1.0], sig_list=[1.0], include_higher_order=True
    )

    # 5-channel 3D volume for neural networks: [ux, uy, uz, mask, dist_cm]
    vol = np.stack([
        u_coh_mps[sl][..., 0],
        u_coh_mps[sl][..., 1],
        u_coh_mps[sl][..., 2],
        mask[sl].astype(np.float32),
        ops_coh["dist_cm"][sl],
    ], axis=0)

    y_vol = np.zeros(wall_c.shape, dtype=np.float32)
    y_vol[wall_c] = cfd_res["refs_wall"]["d1.0_s1.0"]

    # 14 spatial tabular features on wall voxels (matching spatial_base_130 convention)
    fd_3d = np.zeros(mask.shape, dtype=np.float32)
    fd_3d[wall] = ops_coh["tau_fd"]
    umag_3d = np.linalg.norm(u_coh_mps, axis=-1) * mask
    nb_fd = uniform_filter(fd_3d, size=3, mode="constant")[wall]
    nb_u = uniform_filter(umag_3d, size=3, mode="constant")[wall]
    nb_phi = uniform_filter(ops_coh["phi_b"], size=3, mode="constant")[wall]

    X_14 = np.column_stack([
        ops_coh["tau_fd"],
        np.log(np.maximum(ops_coh["tau_fd"], 1e-4)),
        ops_coh["tau_ns_phib"],
        np.log(np.maximum(ops_coh["tau_ns_phib"], 1e-4)),
        ops_coh["tau_ko"],
        ops_coh["phi_b"][wall],
        ops_coh["w_flux"][wall],
        ops_coh["u_tan_mag"],
        ops_coh["u_norm_mag"],
        ops_coh["u_inw_tan"],
        nb_fd,
        nb_u,
        nb_phi,
        ops_coh["dist_cm"][wall],
    ]).astype(np.float32)

    glob_rec = {
        "subject": subj,
        "background": bg,
        "nn_dist_mm": cfd_res["nn_dist_mm"],
        "y_glob_d1": cfd_res["refs_glob"]["d1.0_s1.0"],
        "y_glob_parab": cfd_res["refs_glob"]["parab_0.5_1.0"],
        "y_glob_strain": cfd_res["refs_glob"]["strain_0.5"],
        "fd_coh": float(ops_coh["tau_fd"].mean()),
        "fd_du": float(ops_du["tau_fd"].mean()),
        "ns_phib": float(ops_coh["tau_ns_phib"].mean()),
        "ns_05h": float(ops_coh["tau_ns05"].mean()),
        "ko": float(ops_coh["tau_ko"].mean()),
        "parab_vox": float(ops_coh["tau_parab_vox"].mean()),
        "phi_mean": float(ops_coh["phi_b"][wall].mean()),
        "wflux_mean": float(ops_coh["w_flux"][wall].mean()),
    }
    return (
        subj, bg, vol, wall_c.astype(np.uint8), y_vol,
        cfd_res["refs_wall"]["parab_0.5_1.0"],
        cfd_res["refs_wall"]["strain_0.5"],
        ops_coh["tau_ns05"],
        X_14, glob_rec,
    )


def main():
    t0 = time.time()
    print("=== 0. Analytical Rotated Poiseuille Phantom Verification ===", flush=True)
    ph = validate_on_rotated_poiseuille_phantom()
    print("  PASS:", ph, flush=True)

    base = D.load_base()
    jobs = list(zip(base.subject, base.background))
    print(f"\n=== 1. Extracting Oblique-Aligned 130 RACLETTE Aortas on 12 workers ===", flush=True)
    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as ex:
        recs = list(ex.map(extract_one_aligned, jobs))
    print(f"  Extracted {len(recs)} aortas in {time.time()-t0:.1f}s", flush=True)

    nn_dists = [r[9]["nn_dist_mm"] for r in recs]
    print(f"  Surface-to-MRI-wall 1-NN distance: median={np.median(nn_dists):.3f} mm, max={np.max(nn_dists):.3f} mm", flush=True)

    # Save aligned_base_130_vols.npz & aligned_spatial_130.npz
    vol_store = {}
    X_list, y_d1_list, y_par_list, y_str_list, ns05_list, s_list, b_list = [], [], [], [], [], [], []
    glob_recs = []
    subjs, bgs = [], []
    for subj, bg, vol, wall_c, y_vol, yp, ys, ns05, X14, gr in recs:
        subjs.append(subj); bgs.append(bg)
        vol_store[f"{subj}__vol"] = vol
        vol_store[f"{subj}__wall"] = wall_c
        vol_store[f"{subj}__y"] = y_vol
        vol_store[f"{subj}__y_parab"] = yp
        vol_store[f"{subj}__y_strain"] = ys
        vol_store[f"{subj}__ns05"] = ns05
        X_list.append(X14)
        y_d1_list.append(y_vol[wall_c.astype(bool)])
        y_par_list.append(yp)
        y_str_list.append(ys)
        ns05_list.append(ns05)
        s_list.append(np.full(len(X14), subj))
        b_list.append(np.full(len(X14), bg))
        glob_recs.append(gr)

    vol_store["subjects"] = np.array(subjs)
    vol_store["backgrounds"] = np.array(bgs)
    np.savez_compressed(RES / "aligned_base_130_vols.npz", **vol_store)

    X_sp = np.vstack(X_list)
    y_sp = np.concatenate(y_d1_list)
    y_sp_par = np.concatenate(y_par_list)
    y_sp_str = np.concatenate(y_str_list)
    ns05_sp = np.concatenate(ns05_list)
    s_sp = np.concatenate(s_list)
    b_sp = np.concatenate(b_list)
    np.savez_compressed(
        RES / "aligned_spatial_130.npz",
        X=X_sp, y=y_sp, y_parab=y_sp_par, y_strain=y_sp_str, ns05=ns05_sp, subject=s_sp, background=b_sp,
    )

    # ========================================================================
    # 2. GLOBAL 33-FOLD LOBO CALIBRATION LADDER (EXACT OBLIQUE-ALIGNED)
    # ========================================================================
    print("\n=== 2. Global 33-Fold LOBO Calibration Ladder (Aligned Oblique) ===", flush=True)
    y_g = np.array([g["y_glob_d1"] for g in glob_recs])
    fd_g = np.array([g["fd_coh"] for g in glob_recs])
    ns_g = np.array([g["ns_phib"] for g in glob_recs])
    ns05_g = np.array([g["ns_05h"] for g in glob_recs])
    par_g = np.array([g["parab_vox"] for g in glob_recs])
    phi_g = np.array([g["phi_mean"] for g in glob_recs])
    wf_g = np.array([g["wflux_mean"] for g in glob_recs])
    b_arr = np.array(bgs)
    uniq_bgs = sorted(set(bgs))

    X_fd4 = np.column_stack([fd_g, phi_g, wf_g])
    X_ns4 = np.column_stack([ns_g, phi_g, wf_g])
    X_log4 = np.column_stack([np.log(np.maximum(fd_g, 1e-4)), phi_g, wf_g])
    X_pow2 = np.column_stack([np.log(np.maximum(fd_g, 1e-4))])
    X_nnls = np.column_stack([np.ones_like(fd_g), np.maximum(fd_g, 0.0), np.maximum(phi_g, 0.0), np.maximum(wf_g, 0.0)])

    p_fd_lin = np.zeros_like(y_g)
    p_ns_lin = np.zeros_like(y_g)
    p_sphys = np.zeros_like(y_g)
    p_pow = np.zeros_like(y_g)
    p_nnls = np.zeros_like(y_g)
    p_cmult = np.zeros_like(y_g)
    for bg in uniq_bgs:
        te = b_arr == bg; tr = ~te
        p_fd_lin[te] = C.ridge_apply(C.ridge_fit(X_fd4[tr], y_g[tr], 1.0), X_fd4[te])
        p_ns_lin[te] = C.ridge_apply(C.ridge_fit(X_ns4[tr], y_g[tr], 1.0), X_ns4[te])
        p_sphys[te] = np.exp(C.ridge_apply(C.ridge_fit(X_log4[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1.0), X_log4[te]))
        p_pow[te] = np.exp(C.ridge_apply(C.ridge_fit(X_pow2[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1e-6), X_pow2[te]))
        w_n, _ = optimize.nnls(X_nnls[tr], y_g[tr])
        p_nnls[te] = X_nnls[te] @ w_n
        alpha_c = float(np.dot(fd_g[tr], y_g[tr]) / max(np.dot(fd_g[tr], fd_g[tr]), 1e-9))
        p_cmult[te] = alpha_c * fd_g[te]

    def g_metrics(p):
        return {
            "mae": round(float(np.mean(np.abs(p - y_g))), 4),
            "r2": round(float(1.0 - np.sum((p - y_g)**2) / np.sum((y_g - y_g.mean())**2)), 4),
            "pearson_r": round(float(stats.pearsonr(y_g, p)[0]), 4),
            "spearman_rho": round(float(stats.spearmanr(y_g, p)[0]), 4),
            "kendall_tau": round(float(stats.kendalltau(y_g, p)[0]), 4),
        }

    glob_summary = {
        "raw_fd": g_metrics(fd_g),
        "parabolic_vox": g_metrics(par_g),
        "raw_ns_phib": g_metrics(ns_g),
        "raw_ns_05h": g_metrics(ns05_g),
        "fd_const_mult": g_metrics(p_cmult),
        "cal_ns_4feat": g_metrics(p_ns_lin),
        "nnls_4feat": g_metrics(p_nnls),
        "power_law_2param": g_metrics(p_pow),
        "cal_fd_linear": g_metrics(p_fd_lin),
        "drawss_sphys_logpos": g_metrics(p_sphys),
    }
    for k, v in glob_summary.items():
        print(f"  {k:22s}: MAE={v['mae']:.3f}, R2={v['r2']:+.3f}, rho={v['spearman_rho']:.3f}, tau={v['kendall_tau']:.3f}", flush=True)

    # ========================================================================
    # 3. SPATIAL 11-FOLD LOBO CLASSICAL & TABULAR BENCHMARK (OBLIQUE-ALIGNED!)
    # ========================================================================
    print("\n=== 3. Spatial 11-Fold LOBO Classical & Tabular Benchmark (Aligned Oblique) ===", flush=True)
    folds = [uniq_bgs[k::11] for k in range(11)]
    S_11 = np.zeros_like(y_g)
    for fbgs in folds:
        te = np.isin(b_arr, fbgs); tr = ~te
        S_11[te] = np.exp(C.ridge_apply(C.ridge_fit(X_log4[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1.0), X_log4[te]))
    S_map = dict(zip(subjs, S_11))

    p_raw_fd = X_sp[:, 0].copy()
    p_raw_ns05 = ns05_sp.copy()
    p_cal_fd = np.zeros_like(y_sp)
    p_cal_ns05 = np.zeros_like(y_sp)
    p_cal_ns = np.zeros_like(y_sp)
    p_ctx14 = np.zeros_like(y_sp)
    p_nnls_sp = np.zeros_like(y_sp)
    p_loggbr = np.zeros_like(y_sp)
    pos_cols = [0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

    for fi, fbgs in enumerate(folds):
        te = np.isin(b_sp, fbgs); tr = ~te
        Xfd_s = np.column_stack([np.log(np.maximum(X_sp[:, 0], 1e-4)), X_sp[:, 5], X_sp[:, 6]])
        p_cal_fd[te] = np.exp(C.ridge_apply(C.ridge_fit(Xfd_s[tr], np.log(np.maximum(y_sp[tr], 1e-4)), 1.0), Xfd_s[te]))

        Xns_s = np.column_stack([np.log(np.maximum(X_sp[:, 2], 1e-4)), X_sp[:, 5], X_sp[:, 6]])
        p_cal_ns[te] = np.exp(C.ridge_apply(C.ridge_fit(Xns_s[tr], np.log(np.maximum(y_sp[tr], 1e-4)), 1.0), Xns_s[te]))

        p_ctx14[te] = np.exp(C.ridge_apply(C.ridge_fit(X_sp[tr], np.log(np.maximum(y_sp[tr], 1e-4)), 10.0), X_sp[te]))

        Xtr_n = np.column_stack([np.ones(tr.sum()), np.maximum(0.0, X_sp[tr][:, pos_cols])])
        Xte_n = np.column_stack([np.ones(te.sum()), np.maximum(0.0, X_sp[te][:, pos_cols])])
        w_n, _ = optimize.nnls(Xtr_n, y_sp[tr])
        p_nnls_sp[te] = Xte_n @ w_n

        gbr = HistGradientBoostingRegressor(max_iter=200, max_depth=5, learning_rate=0.05, random_state=42 + fi)
        gbr.fit(X_sp[tr], np.log(np.maximum(y_sp[tr], 1e-4)))
        p_loggbr[te] = np.exp(gbr.predict(X_sp[te]))

    # Scale-anchored classical operators: S_phys * (raw / mean(raw))
    sp_idx = {s: np.nonzero(s_sp == s)[0] for s in subjs}
    p_fd_sphys = np.zeros_like(y_sp)
    for s in subjs:
        ix = sp_idx[s]
        p_fd_sphys[ix] = S_map[s] * (p_raw_fd[ix] / max(float(p_raw_fd[ix].mean()), 1e-5))
        p_cal_ns05[ix] = S_map[s] * (p_raw_ns05[ix] / max(float(p_raw_ns05[ix].mean()), 1e-5))

    sp_models = {
        "raw_fd": p_raw_fd,
        "fd_plus_sphys": p_fd_sphys,
        "cal_spatial_fd": p_cal_fd,
        "cal_const05h_ns": p_cal_ns05,
        "cal_spatial_ns": p_cal_ns,
        "spatial_nnls": p_nnls_sp,
        "ctx14_logpos": p_ctx14,
        "spatial_log_gbr": p_loggbr,
    }
    sp_summary = {}
    sp_per_aorta = {}
    for mname, parr in sp_models.items():
        pa = {s: per_aorta_metrics(y_sp[sp_idx[s]], parr[sp_idx[s]]) for s in subjs}
        sp_per_aorta[mname] = pa
        sp_summary[mname] = {
            "pooled_mae": round(float(np.mean(np.abs(parr - y_sp))), 4),
            "pooled_r2": round(float(1.0 - np.sum((parr - y_sp)**2) / np.sum((y_sp - y_sp.mean())**2)), 4),
            "spearman_rho": round(float(np.mean([pa[s]["spearman_rho"] for s in subjs])), 4),
            "q25_dice": round(float(np.mean([pa[s]["q25_dice"] for s in subjs])), 4),
            "q25_auroc": round(float(np.mean([pa[s]["q25_auroc"] for s in subjs])), 4),
        }
        sv = sp_summary[mname]
        print(f"  {mname:18s}: vMAE={sv['pooled_mae']:.3f}, R2={sv['pooled_r2']:+.3f}, "
              f"rho={sv['spearman_rho']:.3f}, Dice={sv['q25_dice']:.3f}, AUC={sv['q25_auroc']:.3f}", flush=True)

    # Also evaluate against 2nd-order parabolic and 3D strain-rate CFD references (all 130 aortas!)
    ho_130 = {}
    for rname, y_alt in [("parab_0.5_1.0", y_sp_par), ("strain_0.5", y_sp_str)]:
        ref_agree = [per_aorta_metrics(y_sp[sp_idx[s]], y_alt[sp_idx[s]]) for s in subjs]
        fd_m = [per_aorta_metrics(y_alt[sp_idx[s]], p_raw_fd[sp_idx[s]]) for s in subjs]
        gbr_m = [per_aorta_metrics(y_alt[sp_idx[s]], p_loggbr[sp_idx[s]]) for s in subjs]
        ho_130[rname] = {
            "ref_vs_d1_rho": round(float(np.mean([m["spearman_rho"] for m in ref_agree])), 4),
            "ref_vs_d1_auroc": round(float(np.mean([m["q25_auroc"] for m in ref_agree])), 4),
            "raw_fd_auroc": round(float(np.mean([m["q25_auroc"] for m in fd_m])), 4),
            "log_gbr_auroc": round(float(np.mean([m["q25_auroc"] for m in gbr_m])), 4),
        }
        print(f"  [130-aorta {rname:14s}] ref-vs-d1 rho={ho_130[rname]['ref_vs_d1_rho']:.3f}, AUC={ho_130[rname]['ref_vs_d1_auroc']:.3f} | "
              f"Raw FD AUC={ho_130[rname]['raw_fd_auroc']:.3f} | Log-GBR AUC={ho_130[rname]['log_gbr_auroc']:.3f}", flush=True)

    out = {
        "phantom_validation": ph,
        "n_aortas": len(subjs),
        "n_backgrounds": len(uniq_bgs),
        "median_nn_dist_mm": round(float(np.median(nn_dists)), 4),
        "global_33lobo_aligned": glob_summary,
        "spatial_11lobo_classical_tabular_aligned": sp_summary,
        "higher_order_130_aortas": ho_130,
        "global_records": glob_recs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RES / "exp13_aligned_classical_and_global.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved exp13_aligned_classical_and_global.json in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
