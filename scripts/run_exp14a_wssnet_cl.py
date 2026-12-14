"""Exp 14a: Oblique-Aligned WSSNet-CL (C1/C3/C4/C5 + GeomOnly) 11-Fold LOBO x 3 Seeds + VMR Zero-Shot.

Trains on the corrected oblique-aligned aligned_base_130_vols.npz (median 0.606 mm alignment),
compares against aligned FD+S_phys (0.767 Pa, 0.867 AUROC) and Spatial Log-GBR (0.513 Pa, 0.914 AUROC)
with 33-background clustered paired bootstrap 95% CIs, and evaluates zero-shot on VMR CoA (n=13).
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
from scipy.ndimage import distance_transform_edt
import torch

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from drawss.config import FLOWMRI_ROOT, RACLETTE_BASE, RACLETTE_SUPER, RESULTS_DIR as RES, VMR_NPZ
sys.path.insert(0, str(REPO))

from drawss import calibration as C  # noqa: E402
from drawss.models import WSSNet2DPatch  # noqa: E402
from drawss.invivo import SPACING_CM, compute_3d_classical_invivo, decode_4pt_velocity
from drawss.models import unwrap_centerline_orthogonal_flatmap
from drawss.metrics import MU, SEEDS, clustered_paired_bootstrap, per_aorta_metrics
from drawss.models import train_wssnet_cl_worker
from drawss.metrics import paired_boot_1d  # noqa: E402


def main():
    t0 = time.time()
    npz_v = np.load(RES / "aligned_base_130_vols.npz", allow_pickle=True)
    sp = np.load(RES / "aligned_spatial_130.npz", allow_pickle=True)
    e13 = json.loads((RES / "exp13_aligned_classical_and_global.json").read_text())

    subjs = list(npz_v["subjects"])
    bgs = list(npz_v["backgrounds"])
    uniq_bgs = sorted(set(bgs))
    folds = [uniq_bgs[k::11] for k in range(11)]
    y_trues = {s: npz_v[f"{s}__y"][npz_v[f"{s}__wall"].astype(bool)].astype(np.float32) for s in subjs}

    # Exact 11-fold aligned S_phys
    grecs = {g["subject"]: g for g in e13["global_records"]}
    y_g = np.array([grecs[s]["y_glob_d1"] for s in subjs])
    fd_g = np.array([grecs[s]["fd_coh"] for s in subjs])
    phi_g = np.array([grecs[s]["phi_mean"] for s in subjs])
    wf_g = np.array([grecs[s]["wflux_mean"] for s in subjs])
    X_log4 = np.column_stack([np.log(np.maximum(fd_g, 1e-4)), phi_g, wf_g])
    b_arr = np.array(bgs)
    S_11 = np.zeros_like(y_g)
    for fbgs in folds:
        te = np.isin(b_arr, fbgs); tr = ~te
        S_11[te] = np.exp(C.ridge_apply(C.ridge_fit(X_log4[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1.0), X_log4[te]))
    S_map = dict(zip(subjs, S_11))

    # Classical aligned FD + S_phys per-aorta baseline for paired CIs
    s_sp = sp["subject"]
    X_sp = sp["X"]
    sp_idx = {s: np.nonzero(s_sp == s)[0] for s in subjs}
    fd_sphys_pa = {}
    for s in subjs:
        fd_w = X_sp[sp_idx[s], 0]
        p = S_map[s] * (fd_w / max(float(fd_w.mean()), 1e-5))
        fd_sphys_pa[s] = per_aorta_metrics(y_trues[s], p)

    print("1. Extracting aligned 48x48 centerline-orthogonal flatmaps (130 aortas)...", flush=True)
    fmaps, ymaps, valids, sbins, tbins = {}, {}, {}, {}, {}
    for s in subjs:
        fm, ym, vm, sb, tb = unwrap_centerline_orthogonal_flatmap(
            npz_v[f"{s}__vol"], npz_v[f"{s}__wall"].astype(bool), npz_v[f"{s}__y"], grid_n=48
        )
        fmaps[s], ymaps[s], valids[s], sbins[s], tbins[s] = fm, ym, vm, sb, tb

    specs = [
        ("WSSNet_CL_C1", {"norm_target": False, "in_train_norm": False, "corr_w": 0.0}, list(range(9))),
        ("WSSNet_CL_C3", {"norm_target": True,  "in_train_norm": False, "corr_w": 0.0}, list(range(9))),
        ("WSSNet_CL_C4", {"norm_target": True,  "in_train_norm": True,  "corr_w": 0.0}, list(range(9))),
        ("WSSNet_CL_C5", {"norm_target": True,  "in_train_norm": True,  "corr_w": 0.30}, list(range(9))),
        ("WSSNet_CL_GeomOnly", {"norm_target": True, "in_train_norm": True, "corr_w": 0.30}, [4, 6, 7, 8]),
    ]
    jobs = []
    for tag, cfg, ch_idx in specs:
        for sd in SEEDS:
            for fi, fbgs in enumerate(folds):
                fset = set(fbgs)
                tr_s = [s for s, b in zip(subjs, bgs) if b not in fset]
                te_s = [s for s, b in zip(subjs, bgs) if b in fset]
                jobs.append((tag, cfg, sd, fi, tr_s, te_s, fmaps, ymaps, valids, sbins, tbins, ch_idx))
            jobs.append((tag, cfg, sd, -1, subjs, [], fmaps, ymaps, valids, sbins, tbins, ch_idx))

    print(f"2. Training {len(jobs)} aligned WSSNet-CL jobs on 12 workers...", flush=True)
    fold_p = {(t, sd): {} for t, _, _ in specs for sd in SEEDS}
    full_models = {(t, sd): None for t, _, _ in specs for sd in SEEDS}
    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as ex:
        for tag, sd, fi, preds, sd_cpu, mu2, sd2 in ex.map(train_wssnet_cl_worker, jobs):
            if fi >= 0:
                fold_p[(tag, sd)].update(preds)
            else:
                full_models[(tag, sd)] = (sd_cpu, mu2, sd2)

    with (RES / "exp14a_aligned_wssnet_cl_cache.pkl").open("wb") as f:
        pickle.dump((fold_p, full_models), f)

    # Evaluate 3-seed ensembles & single-seed mean +/- SD
    pa_ens = {}
    summary = {}
    for tag, _, _ in specs:
        # Standalone for C1
        if tag == "WSSNet_CL_C1":
            p_std = {s: np.mean([fold_p[(tag, sd)][s] for sd in SEEDS], axis=0) for s in subjs}
            pa_std = {s: per_aorta_metrics(y_trues[s], p_std[s]) for s in subjs}
            yc = np.concatenate([y_trues[s] for s in subjs])
            pc = np.concatenate([p_std[s] for s in subjs])
            g_mae = float(np.mean([abs(float(p_std[s].mean()) - grecs[s]["y_glob_d1"]) for s in subjs]))
            summary["WSSNet_CL_C1_standalone"] = {
                "pooled_mae": round(float(np.mean(np.abs(pc - yc))), 4),
                "pooled_r2": round(float(1.0 - np.sum((pc - yc)**2) / np.sum((yc - yc.mean())**2)), 4),
                "spearman_rho": round(float(np.mean([pa_std[s]["spearman_rho"] for s in subjs])), 4),
                "q25_dice": round(float(np.mean([pa_std[s]["q25_dice"] for s in subjs])), 4),
                "q25_auroc": round(float(np.mean([pa_std[s]["q25_auroc"] for s in subjs])), 4),
                "global_mae": round(g_mae, 4),
            }
            print(f"  [11-LOBO] {'WSSNet_CL_C1_standalone':24s}: vMAE={summary['WSSNet_CL_C1_standalone']['pooled_mae']:.3f}, "
                  f"R2={summary['WSSNet_CL_C1_standalone']['pooled_r2']:+.3f}, rho={summary['WSSNet_CL_C1_standalone']['spearman_rho']:.3f}, "
                  f"AUC={summary['WSSNet_CL_C1_standalone']['q25_auroc']:.3f}, gMAE={g_mae:.3f}", flush=True)

        p_ens = {s: np.mean([S_map[s] * (fold_p[(tag, sd)][s] / max(float(fold_p[(tag, sd)][s].mean()), 1e-5)) for sd in SEEDS], axis=0) for s in subjs}
        pa_ens[tag] = {s: per_aorta_metrics(y_trues[s], p_ens[s]) for s in subjs}
        yc = np.concatenate([y_trues[s] for s in subjs])
        pc = np.concatenate([p_ens[s] for s in subjs])
        summary[tag] = {
            "pooled_mae": round(float(np.mean(np.abs(pc - yc))), 4),
            "pooled_r2": round(float(1.0 - np.sum((pc - yc)**2) / np.sum((yc - yc.mean())**2)), 4),
            "spearman_rho": round(float(np.mean([pa_ens[tag][s]["spearman_rho"] for s in subjs])), 4),
            "q25_dice": round(float(np.mean([pa_ens[tag][s]["q25_dice"] for s in subjs])), 4),
            "q25_auroc": round(float(np.mean([pa_ens[tag][s]["q25_auroc"] for s in subjs])), 4),
        }
        sv = summary[tag]
        print(f"  [11-LOBO] {tag:24s}: vMAE={sv['pooled_mae']:.3f}, R2={sv['pooled_r2']:+.3f}, "
              f"rho={sv['spearman_rho']:.3f}, Dice={sv['q25_dice']:.3f}, AUC={sv['q25_auroc']:.3f}", flush=True)

    # Paired 33-bg clustered bootstrap CIs
    pa_ens["FD_plus_Sphys"] = fd_sphys_pa
    boot = {}
    for lbl, a, b in [
        ("CL_C5_minus_FD_Sphys", "WSSNet_CL_C5", "FD_plus_Sphys"),
        ("CL_C5_minus_GeomOnly", "WSSNet_CL_C5", "WSSNet_CL_GeomOnly"),
        ("CL_C5_minus_C1_posthoc", "WSSNet_CL_C5", "WSSNet_CL_C1"),
        ("CL_C5_minus_C4", "WSSNet_CL_C5", "WSSNet_CL_C4"),
        ("CL_C5_minus_C3", "WSSNet_CL_C5", "WSSNet_CL_C3"),
        ("CL_C4_minus_C3", "WSSNet_CL_C4", "WSSNet_CL_C3"),
    ]:
        boot[lbl] = clustered_paired_bootstrap(pa_ens[a], pa_ens[b], subjs, bgs)
        bm = boot[lbl]
        print(f"  [33-bg CI] {lbl:24s}: dMAE={bm['mae']['diff']:+.3f}{bm['mae']['ci95']} | "
              f"dRho={bm['spearman_rho']['diff']:+.3f}{bm['spearman_rho']['ci95']} | "
              f"dAUC={bm['q25_auroc']['diff']:+.3f}{bm['q25_auroc']['ci95']}", flush=True)

    # Zero-shot VMR CoA (n=13) evaluation
    print("\n3. Zero-Shot External VMR CoA (n=13) Evaluation (Aligned WSSNet-CL)...", flush=True)
    vd = np.load(VMR_NPZ, allow_pickle=True)
    cids = sorted(set(k.split("__")[0] for k in vd.keys()))
    vmr_out = {}
    for cond_name, snr, pv_atten in [("clean_inf", None, False), ("PV_atten_SNR10", 10.0, True)]:
        rng = np.random.default_rng(1234)
        per_c = {t: {"q25_auroc": [], "spearman_rho": []} for t, _, _ in specs}
        per_c["const_05h_ns"] = {"q25_auroc": [], "spearman_rho": []}
        for cid in cids:
            U2 = vd[f"{cid}__U2"].astype(np.float32)
            m2 = vd[f"{cid}__mask2"].astype(bool)
            wc = vd[f"{cid}__wall_coords"]
            y_fem = vd[f"{cid}__y_fem"].astype(np.float32)
            wall2 = np.zeros_like(m2, dtype=bool); wall2[wc[:, 0], wc[:, 1], wc[:, 2]] = True
            dist_cm = distance_transform_edt(m2, sampling=(0.2, 0.2, 0.2)).astype(np.float32)
            phi_c = ndimage.uniform_filter(m2.astype(np.float32), size=2)
            if snr is None:
                U_obs = U2.copy()
            else:
                u_max = float(np.linalg.norm(U2[m2], axis=-1).max())
                U_obs = U2.copy()
                if pv_atten:
                    U_obs = U_obs * np.where(wall2, np.clip(phi_c, 0.25, 0.85), 1.0)[..., None].astype(np.float32)
                U_obs = U_obs + rng.normal(0.0, (1.2 * u_max) / (np.pi * snr), size=U2.shape).astype(np.float32)

            ii, jj, kk = wc[:, 0], wc[:, 1], wc[:, 2]
            gx, gy, gz = np.gradient(dist_cm, 0.2, axis=0), np.gradient(dist_cm, 0.2, axis=1), np.gradient(dist_cm, 0.2, axis=2)
            gn = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-12
            nw = np.stack([gx/gn, gy/gn, gz/gn], axis=-1)[ii, jj, kk]
            uw = U_obs[ii, jj, kk]
            ns05 = MU * np.linalg.norm(uw - np.sum(uw * nw, axis=-1, keepdims=True) * nw, axis=-1) / (0.5 * 0.002)
            m_ns = per_aorta_metrics(y_fem, ns05)
            per_c["const_05h_ns"]["q25_auroc"].append(m_ns["q25_auroc"])
            per_c["const_05h_ns"]["spearman_rho"].append(m_ns["spearman_rho"])

            vol5 = np.stack([U_obs[..., 0], U_obs[..., 1], U_obs[..., 2], m2.astype(np.float32), dist_cm], axis=0)
            yv = np.zeros_like(dist_cm, dtype=np.float32); yv[ii, jj, kk] = y_fem
            fm, _, _, sb, tb = unwrap_centerline_orthogonal_flatmap(vol5, wall2, yv, grid_n=48)
            w_nz = np.argwhere(wall2)
            w_map = {(int(r[0]), int(r[1]), int(r[2])): ix for ix, r in enumerate(w_nz)}
            wc_ord = np.array([w_map[(int(r[0]), int(r[1]), int(r[2]))] for r in wc])

            for tag, _, ch_idx in specs:
                f_sub = fm[ch_idx]
                ps = []
                with torch.no_grad():
                    for sd in SEEDS:
                        sd_cpu, mu2, sd2 = full_models[(tag, sd)]
                        net = WSSNet2DPatch(in_ch=len(ch_idx), base_ch=24)
                        net.load_state_dict({k: torch.from_numpy(v) for k, v in sd_cpu.items()})
                        net.eval()
                        p = net(torch.from_numpy(((f_sub - mu2) / sd2)[None]))[0].numpy()[sb, tb][wc_ord]
                        ps.append(p / max(float(p.mean()), 1e-5))
                mm = per_aorta_metrics(y_fem, np.mean(ps, axis=0))
                per_c[tag]["q25_auroc"].append(mm["q25_auroc"])
                per_c[tag]["spearman_rho"].append(mm["spearman_rho"])

        vmr_out[cond_name] = {
            k: {"q25_auroc": round(float(np.mean(v["q25_auroc"])), 4), "spearman_rho": round(float(np.mean(v["spearman_rho"])), 4)}
            for k, v in per_c.items()
        }
        vmr_out[f"{cond_name}_paired_ci"] = {
            "C5_minus_Const05h": paired_boot_1d(per_c["WSSNet_CL_C5"]["q25_auroc"], per_c["const_05h_ns"]["q25_auroc"]),
            "C5_minus_GeomOnly": paired_boot_1d(per_c["WSSNet_CL_C5"]["q25_auroc"], per_c["WSSNet_CL_GeomOnly"]["q25_auroc"]),
        }
        print(f"  [VMR {cond_name:14s}] Const0.5h={vmr_out[cond_name]['const_05h_ns']['q25_auroc']:.3f} | "
              f"CL-C1={vmr_out[cond_name]['WSSNet_CL_C1']['q25_auroc']:.3f} | "
              f"CL-C4={vmr_out[cond_name]['WSSNet_CL_C4']['q25_auroc']:.3f} | "
              f"CL-C5={vmr_out[cond_name]['WSSNet_CL_C5']['q25_auroc']:.3f} | "
              f"CL-Geom={vmr_out[cond_name]['WSSNet_CL_GeomOnly']['q25_auroc']:.3f}", flush=True)

    out = {"raclette_11lobo_aligned": summary, "paired_33bg_ci": boot, "vmr_zero_shot": vmr_out, "elapsed_s": round(time.time() - t0, 1)}
    (RES / "exp14a_aligned_wssnet_cl.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved exp14a_aligned_wssnet_cl.json in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
