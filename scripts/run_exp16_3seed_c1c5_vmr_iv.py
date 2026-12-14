"""Exp 16: Complete Matched 3-Seed C1-C5 Ablations (Both Backbones), VMR Spatial Log-GBR,
Aligned 3D Spatial TAWSS (429 vols), 12-Aorta Perturbations, Box-Avg 33-bg, and FlowMRI-Net.

Guarantees 100% matched seeds {42, 137, 2025}, identical 11-fold anatomy-disjoint splits,
zero leakage (strictly out-of-fold models for TAWSS, perturbations, box-avg, and RACLETTE),
and identical clean/noise/PV evaluation across Raw FD, Const-0.5h NS, Spatial Log-GBR,
3D U-Net (C1-C5 + GeomOnly), and WSSNet-CL (C1-C5 + GeomOnly) on external VMR (n=13).

Outputs:
  results/exp16_aligned_3seed_complete.json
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
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from drawss.config import FLOWMRI_ROOT, RACLETTE_BASE, RACLETTE_SUPER, RESULTS_DIR as RES, VMR_NPZ
CKPT = RES / "exp14b_ckpt"
CKPT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))

from drawss import calibration as C  # noqa: E402
from drawss.models import WSSNet3D, pad_to_max  # noqa: E402
from drawss.models import WSSNet2DPatch  # noqa: E402
from drawss.invivo import SPACING_CM, compute_3d_classical_invivo, decode_4pt_velocity
from drawss.models import unwrap_centerline_orthogonal_flatmap
from drawss.metrics import MU, SEEDS, clustered_paired_bootstrap, per_aorta_metrics
from drawss.models import train_wssnet_cl_worker
from drawss.metrics import paired_boot_1d  # noqa: E402


def train_3d_job_with_sd(args):
    """Train 3D U-Net job with per-job checkpointing; optionally saves state_dict for OOF inference."""
    tag, cfg, seed, fi, tr_idx, te_idx, npz_path, ch_idx, need_sd = args
    ck_file = CKPT / f"{tag}__s{seed}__f{fi}.pkl"
    if ck_file.exists():
        with ck_file.open("rb") as f:
            res = pickle.load(f)
        # Reuse existing checkpoint if we either don't need sd_cpu or it already has sd_cpu
        if (not need_sd) or (res[4] is not None):
            return res

    torch.set_num_threads(2)
    npz_v = np.load(npz_path, allow_pickle=True)
    subjs = list(npz_v["subjects"])
    vols = [npz_v[f"{s}__vol"][ch_idx] for s in subjs]
    walls = [npz_v[f"{s}__wall"].astype(bool) for s in subjs]
    ys = [npz_v[f"{s}__y"] for s in subjs]

    n_c = len(ch_idx)
    mc = n_c - 2
    cs = np.zeros(n_c); c2 = np.zeros(n_c); cn = 0
    for j in tr_idx:
        m = vols[j][mc] > 0.5
        vm = vols[j][:, m]
        cs += vm.sum(1); c2 += (vm**2).sum(1); cn += vm.shape[1]
    mu = (cs / cn).astype(np.float32)
    sd = np.sqrt(np.maximum(c2 / cn - mu**2, 1e-6)).astype(np.float32)
    mu[mc] = 0.0; sd[mc] = 1.0

    def norm_v(v):
        vn = (v - mu[:, None, None, None]) / sd[:, None, None, None]
        vn[mc] = v[mc]
        return vn

    tr_vols = [norm_v(vols[j]) for j in tr_idx]
    tr_walls = [walls[j] for j in tr_idx]
    if cfg["norm_target"]:
        tr_ys = [ys[j] / max(float(ys[j][walls[j]].mean()), 1e-4) for j in tr_idx]
    else:
        tr_ys = [ys[j] for j in tr_idx]

    sizes = np.array([int(np.prod(v.shape[1:])) for v in tr_vols], dtype=float)
    torch.manual_seed(seed * 100 + (fi if fi >= 0 else 99))
    rng = np.random.default_rng(seed * 100 + (fi if fi >= 0 else 99))
    net = WSSNet3D(in_ch=n_c, base_ch=12)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
    net.train()
    for _ in range(12):
        order = np.argsort(sizes * (1.0 + rng.uniform(-0.25, 0.25, len(sizes))))
        batches = [order[st:st + 8] for st in range(0, len(order), 8)]
        rng.shuffle(batches)
        for bi in batches:
            xb, wb, yb = pad_to_max([tr_vols[k] for k in bi], [tr_walls[k] for k in bi], [tr_ys[k] for k in bi])
            opt.zero_grad()
            pred = net(xb)
            loss = 0.0
            for k in range(len(bi)):
                wk = wb[k]; pk = pred[k][wk]
                if cfg["in_train_norm"]:
                    pk = pk / torch.clamp(pk.mean(), min=1e-5)
                yk = yb[k][wk]
                l1 = F.smooth_l1_loss(pk, yk, beta=0.25)
                if cfg["corr_w"] > 0.0:
                    pc = pk - pk.mean(); yc = yk - yk.mean()
                    corr = (pc * yc).sum() / torch.sqrt((pc**2).sum() * (yc**2).sum() + 1e-8)
                    loss = loss + l1 + cfg["corr_w"] * (1.0 - corr)
                else:
                    loss = loss + l1
            (loss / len(bi)).backward()
            opt.step()
        sched.step()

    net.eval()
    preds = {}
    with torch.no_grad():
        for j in te_idx:
            xt = torch.from_numpy(norm_v(vols[j])[None])
            preds[subjs[j]] = net(xt)[0].numpy()[walls[j]].astype(np.float32)
    sd_cpu = {k: v.cpu().numpy() for k, v in net.state_dict().items()} if need_sd else None
    res = (tag, seed, fi, preds, sd_cpu, mu, sd)
    with ck_file.open("wb") as f:
        pickle.dump(res, f)
    return res


def extract_14_features_vmr(U_obs: np.ndarray, m2: np.ndarray, wall2: np.ndarray, wc: np.ndarray, h_m: float = 0.002):
    """Exact 14-feature tabular vector matching exp13_rebuild_aligned_raclette.py on VMR 2mm grids."""
    dist_m = distance_transform_edt(m2, sampling=(h_m, h_m, h_m)).astype(np.float32)
    dist_cm = dist_m * 100.0
    gx, gy, gz = np.gradient(dist_m, h_m, axis=0), np.gradient(dist_m, h_m, axis=1), np.gradient(dist_m, h_m, axis=2)
    gn = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-12
    n_vol = np.stack([gx / gn, gy / gn, gz / gn], axis=-1)

    ii, jj, kk = wc[:, 0], wc[:, 1], wc[:, 2]
    nw = n_vol[ii, jj, kk]
    uw = U_obs[ii, jj, kk]
    u_norm = np.sum(uw * nw, axis=-1, keepdims=True)
    u_tan = uw - u_norm * nw
    u_tan_mag = np.linalg.norm(u_tan, axis=-1)
    u_norm_mag = np.abs(u_norm[:, 0])

    # Central FD directional derivative along inward normal
    g_vec = np.zeros((len(ii), 3), dtype=np.float32)
    for c in range(3):
        du_x, du_y, du_z = np.gradient(U_obs[..., c], h_m)
        g_vec[:, c] = nw[:, 0] * du_x[ii, jj, kk] + nw[:, 1] * du_y[ii, jj, kk] + nw[:, 2] * du_z[ii, jj, kk]
    g_tan = g_vec - np.sum(g_vec * nw, axis=-1, keepdims=True) * nw
    tau_fd = (MU * np.linalg.norm(g_tan, axis=-1)).astype(np.float32)

    # Blood fraction approximation (2x2x2 box filter of binary mask, matching Methods)
    phi_b = np.clip(uniform_filter(m2.astype(np.float32), size=2), 0.05, 1.0)
    w_flux = phi_b.copy()
    tau_ns_phib = (MU * u_tan_mag / (np.clip(phi_b[ii, jj, kk], 0.15, 1.0) * h_m)).astype(np.float32)
    tau_ko = tau_ns_phib.copy()
    tau_ns05 = (MU * u_tan_mag / (0.5 * h_m)).astype(np.float32)

    # Inward velocity 1 voxel along normal
    pts_inw = np.column_stack([ii, jj, kk]).astype(np.float32) + nw
    u_inw = np.column_stack([
        ndimage.map_coordinates(U_obs[..., c], pts_inw.T, order=1, mode="nearest") for c in range(3)
    ])
    u_inw_tan = np.linalg.norm(u_inw - np.sum(u_inw * nw, axis=-1, keepdims=True) * nw, axis=-1).astype(np.float32)

    fd_3d = np.zeros(m2.shape, dtype=np.float32)
    fd_3d[ii, jj, kk] = tau_fd
    umag_3d = np.linalg.norm(U_obs, axis=-1) * m2
    nb_fd = uniform_filter(fd_3d, size=3, mode="constant")[ii, jj, kk]
    nb_u = uniform_filter(umag_3d, size=3, mode="constant")[ii, jj, kk]
    nb_phi = uniform_filter(phi_b, size=3, mode="constant")[ii, jj, kk]

    X14 = np.column_stack([
        tau_fd,
        np.log(np.maximum(tau_fd, 1e-4)),
        tau_ns_phib,
        np.log(np.maximum(tau_ns_phib, 1e-4)),
        tau_ko,
        phi_b[ii, jj, kk],
        w_flux[ii, jj, kk],
        u_tan_mag,
        u_norm_mag,
        u_inw_tan,
        nb_fd,
        nb_u,
        nb_phi,
        dist_cm[ii, jj, kk],
    ]).astype(np.float32)
    return X14, tau_fd, tau_ns05, tau_ns_phib, dist_cm, phi_b


def summarize_spatial(p_dict: dict, y_trues: dict, subjs: list[str], y_glob_map: dict | None = None) -> tuple[dict, dict]:
    pa = {s: per_aorta_metrics(y_trues[s], p_dict[s]) for s in subjs}
    yp = np.concatenate([y_trues[s] for s in subjs])
    pp = np.concatenate([p_dict[s] for s in subjs])
    vmae = float(np.mean(np.abs(pp - yp)))
    vr2 = float(1.0 - np.sum((pp - yp) ** 2) / np.sum((yp - yp.mean()) ** 2))
    out = {
        "vox_mae": round(vmae, 4),
        "vox_r2": round(vr2, 4),
        "spearman_rho": round(float(np.mean([pa[s]["spearman_rho"] for s in subjs])), 4),
        "q25_dice": round(float(np.mean([pa[s]["q25_dice"] for s in subjs])), 4),
        "q25_auroc": round(float(np.mean([pa[s]["q25_auroc"] for s in subjs])), 4),
    }
    if y_glob_map is not None:
        yg = np.array([y_glob_map[s] for s in subjs])
        pg = np.array([float(p_dict[s].mean()) for s in subjs])
        out["glob_mae"] = round(float(np.mean(np.abs(pg - yg))), 4)
        out["glob_rho"] = round(float(stats.spearmanr(yg, pg)[0]), 4)
    return out, pa


def main():
    t0 = time.time()
    print("=" * 74, flush=True)
    print("EXP 16: MATCHED 3-SEED C1-C5 (BOTH BACKBONES), VMR LOG-GBR, TAWSS, IN VIVO", flush=True)
    print("=" * 74, flush=True)

    npz_path = str(RES / "aligned_base_130_vols.npz")
    npz_v = np.load(npz_path, allow_pickle=True)
    sp = np.load(RES / "aligned_spatial_130.npz", allow_pickle=True)
    e13 = json.loads((RES / "exp13_aligned_classical_and_global.json").read_text())

    subjs = list(npz_v["subjects"])
    bgs = list(npz_v["backgrounds"])
    uniq_bgs = sorted(set(bgs))
    folds = [uniq_bgs[k::11] for k in range(11)]
    bg_to_fold = {bg: fi for fi, fbgs in enumerate(folds) for bg in fbgs}
    y_trues = {s: npz_v[f"{s}__y"][npz_v[f"{s}__wall"].astype(bool)].astype(np.float32) for s in subjs}

    grecs = {g["subject"]: g for g in e13["global_records"]}
    y_g = np.array([grecs[s]["y_glob_d1"] for s in subjs])
    y_glob_map = dict(zip(subjs, y_g))
    fd_g = np.array([grecs[s]["fd_coh"] for s in subjs])
    phi_g = np.array([grecs[s]["phi_mean"] for s in subjs])
    wf_g = np.array([grecs[s]["wflux_mean"] for s in subjs])
    X_log4 = np.column_stack([np.log(np.maximum(fd_g, 1e-4)), phi_g, wf_g])
    X_lin4 = np.column_stack([fd_g, phi_g, wf_g])
    b_arr = np.array(bgs)

    # Exact 11-fold S_phys & 33-fold S_phys
    S_11 = np.zeros_like(y_g)
    for fbgs in folds:
        te = np.isin(b_arr, fbgs); tr = ~te
        S_11[te] = np.exp(C.ridge_apply(C.ridge_fit(X_log4[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1.0), X_log4[te]))
    S_map = dict(zip(subjs, S_11))

    # Full-130 S_phys model for external VMR & FlowMRI-Net
    sphys_full_b = C.ridge_fit(X_log4, np.log(np.maximum(y_g, 1e-4)), 1.0)
    # 33-fold scale heads for Table S11 (scale-head ablation)
    S33_cmult = np.zeros_like(y_g)
    S33_aff = np.zeros_like(y_g)
    S33_lin4 = np.zeros_like(y_g)
    S33_sphys = np.zeros_like(y_g)
    for bg in uniq_bgs:
        te = (b_arr == bg); tr = ~te
        S33_cmult[te] = float(np.dot(fd_g[tr], y_g[tr]) / max(np.dot(fd_g[tr], fd_g[tr]), 1e-9)) * fd_g[te]
        S33_aff[te] = C.ridge_apply(C.ridge_fit(fd_g[tr, None], y_g[tr], 1e-3), fd_g[te, None])
        S33_lin4[te] = C.ridge_apply(C.ridge_fit(X_lin4[tr], y_g[tr], 1.0), X_lin4[te])
        S33_sphys[te] = np.exp(C.ridge_apply(C.ridge_fit(X_log4[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1.0), X_log4[te]))

    # Aligned FD + S_phys and Spatial Log-GBR (11-fold OOF + full-130 model for VMR)
    s_sp = sp["subject"]; X_sp = sp["X"]; y_sp = sp["y"]; b_sp = sp["background"]
    sp_idx = {s: np.nonzero(s_sp == s)[0] for s in subjs}
    fd_sphys_p = {s: S_map[s] * (X_sp[sp_idx[s], 0] / max(float(X_sp[sp_idx[s], 0].mean()), 1e-5)) for s in subjs}
    _, fd_sphys_pa = summarize_spatial(fd_sphys_p, y_trues, subjs, y_glob_map)

    print("\n[1/7] Fitting Spatial Log-GBR (11-fold OOF + full-130 for VMR)...", flush=True)
    loggbr_oof_vox = np.zeros_like(y_sp)
    loggbr_fold_models = {}
    for fi, fbgs in enumerate(folds):
        te = np.isin(b_sp, fbgs); tr = ~te
        gbr = HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42)
        gbr.fit(X_sp[tr], np.log(np.maximum(y_sp[tr], 1e-4)))
        loggbr_oof_vox[te] = np.exp(gbr.predict(X_sp[te]))
        loggbr_fold_models[fi] = gbr
    gbr_full = HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42)
    gbr_full.fit(X_sp, np.log(np.maximum(y_sp, 1e-4)))
    loggbr_p = {s: loggbr_oof_vox[sp_idx[s]].astype(np.float32) for s in subjs}
    loggbr_sphys_p = {s: S_map[s] * (loggbr_p[s] / max(float(loggbr_p[s].mean()), 1e-5)) for s in subjs}
    loggbr_sum, loggbr_pa = summarize_spatial(loggbr_p, y_trues, subjs, y_glob_map)
    loggbr_sphys_sum, _ = summarize_spatial(loggbr_sphys_p, y_trues, subjs, y_glob_map)
    print(f"  Spatial Log-GBR: MAE={loggbr_sum['vox_mae']:.3f}, R2={loggbr_sum['vox_r2']:+.3f}, "
          f"AUC={loggbr_sum['q25_auroc']:.3f} | +S_phys: MAE={loggbr_sphys_sum['vox_mae']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # PART 2: WSSNet-CL COMPLETE 3-SEED C1-C5 + GeomOnly
    # ------------------------------------------------------------------
    print("\n[2/7] Completing WSSNet-CL 3-seed C1-C5 + GeomOnly (adding C2 to exp14a cache)...", flush=True)
    with (RES / "exp14a_aligned_wssnet_cl_cache.pkl").open("rb") as f:
        cl_cache = pickle.load(f)
    cl_fold_p, cl_full_models = cl_cache

    # Extract flatmaps once to train WSSNet_CL_C2 (3 seeds x 12 jobs = 36 jobs)
    fmaps, ymaps, valids, sbins, tbins = {}, {}, {}, {}, {}
    for s in subjs:
        fm, ym, vm, sb, tb = unwrap_centerline_orthogonal_flatmap(
            npz_v[f"{s}__vol"], npz_v[f"{s}__wall"].astype(bool), npz_v[f"{s}__y"], grid_n=48
        )
        fmaps[s], ymaps[s], valids[s], sbins[s], tbins[s] = fm, ym, vm, sb, tb

    c2_tag = "WSSNet_CL_C2"
    c2_cfg = {"norm_target": False, "in_train_norm": False, "corr_w": 0.30}
    c2_jobs = []
    for sd in SEEDS:
        cl_fold_p[(c2_tag, sd)] = {}
        for fi, fbgs in enumerate(folds):
            fset = set(fbgs)
            tr_s = [s for s, b in zip(subjs, bgs) if b not in fset]
            te_s = [s for s, b in zip(subjs, bgs) if b in fset]
            c2_jobs.append((c2_tag, c2_cfg, sd, fi, tr_s, te_s, fmaps, ymaps, valids, sbins, tbins, list(range(9))))
        c2_jobs.append((c2_tag, c2_cfg, sd, -1, subjs, [], fmaps, ymaps, valids, sbins, tbins, list(range(9))))

    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as ex:
        for tag, sd, fi, preds, sd_cpu, mu2, sd2 in ex.map(train_wssnet_cl_worker, c2_jobs):
            if fi >= 0:
                cl_fold_p[(tag, sd)].update(preds)
            else:
                cl_full_models[(tag, sd)] = (sd_cpu, mu2, sd2)

    cl_tags = ["WSSNet_CL_GeomOnly", "WSSNet_CL_C1", "WSSNet_CL_C2", "WSSNet_CL_C3", "WSSNet_CL_C4", "WSSNet_CL_C5"]
    cl_summary = {}
    cl_pa_ens = {}
    for tag in cl_tags:
        if tag == "WSSNet_CL_C1":
            # Standalone C1 (no post-hoc S_phys)
            p_std = {s: np.mean([cl_fold_p[(tag, sd)][s] for sd in SEEDS], axis=0) for s in subjs}
            s_std, _ = summarize_spatial(p_std, y_trues, subjs, y_glob_map)
            cl_summary["WSSNet_CL_C1_standalone"] = s_std
        # Per-seed single-seed metrics (mean +/- sd) + 3-seed ensemble with S_phys
        seed_sums = []
        for sd in SEEDS:
            p_sd = {s: S_map[s] * (cl_fold_p[(tag, sd)][s] / max(float(cl_fold_p[(tag, sd)][s].mean()), 1e-5)) for s in subjs}
            ss, _ = summarize_spatial(p_sd, y_trues, subjs, y_glob_map)
            seed_sums.append(ss)
        p_ens = {s: np.mean([S_map[s] * (cl_fold_p[(tag, sd)][s] / max(float(cl_fold_p[(tag, sd)][s].mean()), 1e-5)) for sd in SEEDS], axis=0) for s in subjs}
        s_ens, pa_ens = summarize_spatial(p_ens, y_trues, subjs, y_glob_map)
        s_ens["single_seed_mean_sd"] = {
            k: f"{np.mean([x[k] for x in seed_sums]):.4f} +/- {np.std([x[k] for x in seed_sums]):.4f}"
            for k in ["vox_mae", "vox_r2", "spearman_rho", "q25_dice", "q25_auroc"]
        }
        cl_summary[tag] = s_ens
        cl_pa_ens[tag] = pa_ens
        print(f"  [CL {tag:18s}] ens MAE={s_ens['vox_mae']:.3f}, R2={s_ens['vox_r2']:+.3f}, "
              f"rho={s_ens['spearman_rho']:.3f}, Dice={s_ens['q25_dice']:.3f}, AUC={s_ens['q25_auroc']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # PART 3: 3D U-NET COMPLETE 3-SEED C1-C5 + GeomOnly (216 jobs, reusing ckpts)
    # ------------------------------------------------------------------
    print("\n[3/7] Completing 3D U-Net 3-seed C1-C5 + GeomOnly (12 workers, reusing exp14b_ckpt)...", flush=True)
    specs_3d = [
        ("UNet3D_GeomOnly", {"norm_target": True,  "in_train_norm": True,  "corr_w": 0.30}, [3, 4]),
        ("UNet3D_C1",       {"norm_target": False, "in_train_norm": False, "corr_w": 0.0},  [0, 1, 2, 3, 4]),
        ("UNet3D_C2",       {"norm_target": False, "in_train_norm": False, "corr_w": 0.30}, [0, 1, 2, 3, 4]),
        ("UNet3D_C3",       {"norm_target": True,  "in_train_norm": False, "corr_w": 0.0},  [0, 1, 2, 3, 4]),
        ("UNet3D_C4",       {"norm_target": True,  "in_train_norm": True,  "corr_w": 0.0},  [0, 1, 2, 3, 4]),
        ("UNet3D_C5",       {"norm_target": True,  "in_train_norm": True,  "corr_w": 0.30}, [0, 1, 2, 3, 4]),
    ]
    jobs_3d = []
    for tag, cfg, ch_idx in specs_3d:
        for sd in SEEDS:
            for fi, fbgs in enumerate(folds):
                fset = set(fbgs)
                tr_idx = [i for i, b in enumerate(bgs) if b not in fset]
                te_idx = [i for i, b in enumerate(bgs) if b in fset]
                # Save fold state_dict for C1 & C5 so OOF 3D TAWSS, perturbations, and box-avg are leakage-free!
                need_sd = tag in ("UNet3D_C1", "UNet3D_C5")
                jobs_3d.append((tag, cfg, sd, fi, tr_idx, te_idx, npz_path, ch_idx, need_sd))
            jobs_3d.append((tag, cfg, sd, -1, list(range(len(subjs))), [], npz_path, ch_idx, True))

    fold_p_3d = {(t, sd): {} for t, _, _ in specs_3d for sd in SEEDS}
    fold_models_3d = {}  # (tag, sd, fi) -> (sd_cpu, mu, std)
    full_models_3d = {}  # (tag, sd) -> (sd_cpu, mu, std)

    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as ex:
        for done_i, (tag, sd, fi, preds, sd_cpu, mu, std) in enumerate(ex.map(train_3d_job_with_sd, jobs_3d), 1):
            if fi >= 0:
                fold_p_3d[(tag, sd)].update(preds)
                if sd_cpu is not None:
                    fold_models_3d[(tag, sd, fi)] = (sd_cpu, mu, std)
            else:
                full_models_3d[(tag, sd)] = (sd_cpu, mu, std)
            if done_i % 36 == 0 or done_i == len(jobs_3d):
                print(f"    3D U-Net progress: {done_i}/{len(jobs_3d)} jobs ({time.time() - t0:.0f}s)", flush=True)

    u3d_summary = {}
    u3d_pa_ens = {}
    u3d_ens_preds = {}
    for tag, _, _ in specs_3d:
        if tag == "UNet3D_C1":
            p_std = {s: np.mean([fold_p_3d[(tag, sd)][s] for sd in SEEDS], axis=0) for s in subjs}
            s_std, _ = summarize_spatial(p_std, y_trues, subjs, y_glob_map)
            u3d_summary["UNet3D_C1_standalone"] = s_std
            u3d_ens_preds["UNet3D_C1_standalone"] = p_std
        seed_sums = []
        for sd in SEEDS:
            p_sd = {s: S_map[s] * (fold_p_3d[(tag, sd)][s] / max(float(fold_p_3d[(tag, sd)][s].mean()), 1e-5)) for s in subjs}
            ss, _ = summarize_spatial(p_sd, y_trues, subjs, y_glob_map)
            seed_sums.append(ss)
        p_ens = {s: np.mean([S_map[s] * (fold_p_3d[(tag, sd)][s] / max(float(fold_p_3d[(tag, sd)][s].mean()), 1e-5)) for sd in SEEDS], axis=0) for s in subjs}
        s_ens, pa_ens = summarize_spatial(p_ens, y_trues, subjs, y_glob_map)
        s_ens["single_seed_mean_sd"] = {
            k: f"{np.mean([x[k] for x in seed_sums]):.4f} +/- {np.std([x[k] for x in seed_sums]):.4f}"
            for k in ["vox_mae", "vox_r2", "spearman_rho", "q25_dice", "q25_auroc"]
        }
        u3d_summary[tag] = s_ens
        u3d_pa_ens[tag] = pa_ens
        u3d_ens_preds[tag] = p_ens
        print(f"  [3D {tag:16s}] ens MAE={s_ens['vox_mae']:.3f}, R2={s_ens['vox_r2']:+.3f}, "
              f"rho={s_ens['spearman_rho']:.3f}, Dice={s_ens['q25_dice']:.3f}, AUC={s_ens['q25_auroc']:.3f}", flush=True)

    # Paired 33-bg clustered bootstrap 95% CIs (3-seed ensembles for BOTH backbones!)
    pairs_rac = [
        ("3D_C5_minus_GeomOnly", u3d_pa_ens["UNet3D_C5"], u3d_pa_ens["UNet3D_GeomOnly"]),
        ("CL_C5_minus_GeomOnly", cl_pa_ens["WSSNet_CL_C5"], cl_pa_ens["WSSNet_CL_GeomOnly"]),
        ("3D_C5_minus_FD_Sphys", u3d_pa_ens["UNet3D_C5"], fd_sphys_pa),
        ("CL_C5_minus_FD_Sphys", cl_pa_ens["WSSNet_CL_C5"], fd_sphys_pa),
        ("LogGBR_minus_FD_Sphys", loggbr_pa, fd_sphys_pa),
        ("3D_C5_minus_C1_PostHoc", u3d_pa_ens["UNet3D_C5"], u3d_pa_ens["UNet3D_C1"]),
        ("3D_C5_minus_C2", u3d_pa_ens["UNet3D_C5"], u3d_pa_ens["UNet3D_C2"]),
        ("3D_C5_minus_C3", u3d_pa_ens["UNet3D_C5"], u3d_pa_ens["UNet3D_C3"]),
        ("3D_C5_minus_C4", u3d_pa_ens["UNet3D_C5"], u3d_pa_ens["UNet3D_C4"]),
        ("CL_C5_minus_C1_PostHoc", cl_pa_ens["WSSNet_CL_C5"], cl_pa_ens["WSSNet_CL_C1"]),
        ("CL_C5_minus_C2", cl_pa_ens["WSSNet_CL_C5"], cl_pa_ens["WSSNet_CL_C2"]),
        ("CL_C5_minus_C3", cl_pa_ens["WSSNet_CL_C5"], cl_pa_ens["WSSNet_CL_C3"]),
        ("CL_C5_minus_C4", cl_pa_ens["WSSNet_CL_C5"], cl_pa_ens["WSSNet_CL_C4"]),
        ("LogGBR_minus_3D_C5", loggbr_pa, u3d_pa_ens["UNet3D_C5"]),
        ("CL_C5_minus_LogGBR", cl_pa_ens["WSSNet_CL_C5"], loggbr_pa),
    ]
    paired_33bg = {lbl: clustered_paired_bootstrap(a, b, subjs, bgs) for lbl, a, b in pairs_rac}

    # Table S11: Scale-head component ablation (paired with aligned 3D U-Net C5 pattern and Log-GBR)
    scale_ablation = {}
    c5_unit = {s: u3d_ens_preds["UNet3D_C5"][s] / max(float(u3d_ens_preds["UNet3D_C5"][s].mean()), 1e-5) for s in subjs}
    gbr_unit = {s: loggbr_p[s] / max(float(loggbr_p[s].mean()), 1e-5) for s in subjs}
    fd_unit = {s: X_sp[sp_idx[s], 0] / max(float(X_sp[sp_idx[s], 0].mean()), 1e-5) for s in subjs}
    for name, unit_m, s_arr in [
        ("FD_ConstMult", fd_unit, S33_cmult),
        ("3D_C1_Standalone", None, None),
        ("3D_C5_ConstFD", c5_unit, S33_cmult),
        ("3D_C5_AffineFD", c5_unit, S33_aff),
        ("3D_C5_LinearFD4", c5_unit, S33_lin4),
        ("3D_C5_Sphys_LogPos", c5_unit, S33_sphys),
        ("LogGBR_Sphys_LogPos", gbr_unit, S33_sphys),
    ]:
        if unit_m is None:
            scale_ablation[name] = u3d_summary["UNet3D_C1_standalone"]
        else:
            sm = dict(zip(subjs, s_arr))
            pd = {s: sm[s] * unit_m[s] for s in subjs}
            scale_ablation[name], _ = summarize_spatial(pd, y_trues, subjs, y_glob_map)

    # Also compute aligned 3D U-Net C5 voxel empirical 90% interval width & deferral at tau=2.5 Pa
    yp_all = np.concatenate([y_trues[s] for s in subjs])
    pp_c5_all = np.concatenate([u3d_ens_preds["UNet3D_C5"][s] for s in subjs])
    q90_c5 = float(np.percentile(np.abs(yp_all - pp_c5_all), 90.0))
    lo_c5v = np.maximum(0.0, pp_c5_all - q90_c5)
    hi_c5v = pp_c5_all + q90_c5
    c5_vox_uq = {
        "mean_width": round(float(np.mean(hi_c5v - lo_c5v)), 4),
        "low_call_pct": round(float(100.0 * np.mean(hi_c5v < 2.5)), 2),
        "deferral_pct": round(float(100.0 * np.mean(~((hi_c5v < 2.5) | (lo_c5v > 2.5)))), 2),
        "emp_fdp_pct": round(float(100.0 * np.mean(yp_all[hi_c5v < 2.5] >= 2.5)), 2) if np.any(hi_c5v < 2.5) else None,
    }

    # ------------------------------------------------------------------
    # PART 4: EXTERNAL VMR CoA (n=13) — ALL MODELS + SPATIAL LOG-GBR!
    # ------------------------------------------------------------------
    print("\n[4/7] External VMR CoA (n=13): Raw FD, Const-0.5h NS, Spatial Log-GBR, 3D C1-C5, CL C1-C5...", flush=True)
    # Build full-130 3-seed ensembles for 3D U-Net & WSSNet-CL
    nets_3d = {}
    for tag, _, ch_idx in specs_3d:
        ml = []
        for sd in SEEDS:
            sd_cpu, mu, std = full_models_3d[(tag, sd)]
            net = WSSNet3D(in_ch=len(ch_idx), base_ch=12)
            net.load_state_dict({k: torch.from_numpy(v) for k, v in sd_cpu.items()})
            net.eval()
            ml.append((net, mu, std))
        nets_3d[tag] = (ml, ch_idx)

    cl_ch_map = {t: ([4, 6, 7, 8] if "GeomOnly" in t else list(range(9))) for t in cl_tags}
    nets_cl = {}
    for tag in cl_tags:
        ch_idx = cl_ch_map[tag]
        ml = []
        for sd in SEEDS:
            sd_cpu, mu2, sd2 = cl_full_models[(tag, sd)]
            net = WSSNet2DPatch(in_ch=len(ch_idx), base_ch=24)
            net.load_state_dict({k: torch.from_numpy(v) for k, v in sd_cpu.items()})
            net.eval()
            ml.append((net, mu2, sd2))
        nets_cl[tag] = (ml, ch_idx)

    vd = np.load(VMR_NPZ, allow_pickle=True)
    cids = sorted(set(k.split("__")[0] for k in vd.keys()))

    vmr_conds = [
        ("clean_inf", None, False),
        ("SNR20", 20.0, False),
        ("SNR10", 10.0, False),
        ("SNR5", 5.0, False),
        ("PV_atten_clean", None, True),
        ("PV_atten_SNR10", 10.0, True),
    ]
    all_vmr_models = ["raw_fd", "const_05h_ns", "ns_phib", "spatial_loggbr"] + [t for t, _, _ in specs_3d] + cl_tags
    vmr_out = {}

    # Also collect clean global values for zero-shot global MAE & LOO-13 recalibration
    vmr_glob_y, vmr_glob_fd, vmr_glob_ns05, vmr_glob_sphys, vmr_glob_3dc1 = [], [], [], [], []

    for cond_name, snr, pv_atten in vmr_conds:
        rng = np.random.default_rng(1234)
        per_c = {m: {"q25_auroc": [], "spearman_rho": [], "q25_dice": []} for m in all_vmr_models}
        for cid in cids:
            U2 = vd[f"{cid}__U2"].astype(np.float32)
            m2 = vd[f"{cid}__mask2"].astype(bool)
            wc = vd[f"{cid}__wall_coords"]
            y_fem = vd[f"{cid}__y_fem"].astype(np.float32)
            wall2 = np.zeros_like(m2, dtype=bool); wall2[wc[:, 0], wc[:, 1], wc[:, 2]] = True
            phi_c = ndimage.uniform_filter(m2.astype(np.float32), size=2)
            U_obs = U2.copy()
            if pv_atten:
                U_obs = U_obs * np.where(wall2, np.clip(phi_c, 0.25, 0.85), 1.0)[..., None].astype(np.float32)
            if snr is not None:
                u_max = float(np.linalg.norm(U2[m2], axis=-1).max())
                U_obs = U_obs + rng.normal(0.0, (1.2 * u_max) / (np.pi * snr), size=U2.shape).astype(np.float32)

            X14, tau_fd, tau_ns05, tau_ns_phib, dist_cm, phi_b = extract_14_features_vmr(U_obs, m2, wall2, wc)
            p_gbr = np.exp(gbr_full.predict(X14)).astype(np.float32)

            for mname, pred_w in [("raw_fd", tau_fd), ("const_05h_ns", tau_ns05), ("ns_phib", tau_ns_phib), ("spatial_loggbr", p_gbr)]:
                mm = per_aorta_metrics(y_fem, pred_w)
                per_c[mname]["q25_auroc"].append(mm["q25_auroc"])
                per_c[mname]["spearman_rho"].append(mm["spearman_rho"])
                per_c[mname]["q25_dice"].append(mm["q25_dice"])

            ii, jj, kk = wc[:, 0], wc[:, 1], wc[:, 2]
            vol5 = np.stack([U_obs[..., 0], U_obs[..., 1], U_obs[..., 2], m2.astype(np.float32), dist_cm], axis=0)

            # 3D U-Net 3-seed ensembles
            for tag, (ml, ch_idx) in nets_3d.items():
                v_sub = vol5[ch_idx]; mc = len(ch_idx) - 2
                ps_norm, ps_raw = [], []
                with torch.no_grad():
                    for net, mu, std in ml:
                        vn = (v_sub - mu[:, None, None, None]) / std[:, None, None, None]; vn[mc] = v_sub[mc]
                        p = net(torch.from_numpy(vn[None]))[0].numpy()[ii, jj, kk]
                        ps_raw.append(p)
                        ps_norm.append(p / max(float(p.mean()), 1e-5))
                mm = per_aorta_metrics(y_fem, np.mean(ps_norm, axis=0))
                per_c[tag]["q25_auroc"].append(mm["q25_auroc"])
                per_c[tag]["spearman_rho"].append(mm["spearman_rho"])
                per_c[tag]["q25_dice"].append(mm["q25_dice"])
                if cond_name == "clean_inf" and tag == "UNet3D_C1":
                    vmr_glob_3dc1.append(float(np.mean(ps_raw)))

            # WSSNet-CL 3-seed ensembles
            y_dummy = np.zeros_like(m2, dtype=np.float32); y_dummy[ii, jj, kk] = y_fem
            fm, _, _, sb, tb = unwrap_centerline_orthogonal_flatmap(vol5, wall2, y_dummy, grid_n=48)
            for tag, (ml, ch_idx) in nets_cl.items():
                f_sub = fm[ch_idx]
                ps_norm = []
                with torch.no_grad():
                    for net, mu2, sd2 in ml:
                        fn = (f_sub - mu2.reshape(-1, 1, 1)) / sd2.reshape(-1, 1, 1)
                        p2 = net(torch.from_numpy(fn[None]))[0].numpy()[sb, tb]
                        ps_norm.append(p2 / max(float(p2.mean()), 1e-5))
                mm = per_aorta_metrics(y_fem, np.mean(ps_norm, axis=0))
                per_c[tag]["q25_auroc"].append(mm["q25_auroc"])
                per_c[tag]["spearman_rho"].append(mm["spearman_rho"])
                per_c[tag]["q25_dice"].append(mm["q25_dice"])

            if cond_name == "clean_inf":
                vmr_glob_y.append(float(y_fem.mean()))
                vmr_glob_fd.append(float(tau_fd.mean()))
                vmr_glob_ns05.append(float(tau_ns05.mean()))
                x_g = np.array([[np.log(max(float(tau_fd.mean()), 1e-4)), float(phi_b[ii, jj, kk].mean()), float(phi_b[ii, jj, kk].mean())]])
                vmr_glob_sphys.append(float(np.exp(C.ridge_apply(sphys_full_b, x_g))[0]))

        vmr_out[cond_name] = {
            m: {
                "q25_auroc": round(float(np.mean(v["q25_auroc"])), 4),
                "spearman_rho": round(float(np.mean(v["spearman_rho"])), 4),
                "q25_dice": round(float(np.mean(v["q25_dice"])), 4),
            } for m, v in per_c.items()
        }
        vmr_out[f"{cond_name}_paired_ci"] = {
            "3D_C5_minus_Const05h": paired_boot_1d(per_c["UNet3D_C5"]["q25_auroc"], per_c["const_05h_ns"]["q25_auroc"]),
            "CL_C5_minus_Const05h": paired_boot_1d(per_c["WSSNet_CL_C5"]["q25_auroc"], per_c["const_05h_ns"]["q25_auroc"]),
            "LogGBR_minus_Const05h": paired_boot_1d(per_c["spatial_loggbr"]["q25_auroc"], per_c["const_05h_ns"]["q25_auroc"]),
            "3D_C5_minus_LogGBR": paired_boot_1d(per_c["UNet3D_C5"]["q25_auroc"], per_c["spatial_loggbr"]["q25_auroc"]),
            "CL_C5_minus_LogGBR": paired_boot_1d(per_c["WSSNet_CL_C5"]["q25_auroc"], per_c["spatial_loggbr"]["q25_auroc"]),
            "3D_C5_minus_C1": paired_boot_1d(per_c["UNet3D_C5"]["q25_auroc"], per_c["UNet3D_C1"]["q25_auroc"]),
            "3D_C5_minus_C4": paired_boot_1d(per_c["UNet3D_C5"]["q25_auroc"], per_c["UNet3D_C4"]["q25_auroc"]),
            "3D_C5_minus_GeomOnly": paired_boot_1d(per_c["UNet3D_C5"]["q25_auroc"], per_c["UNet3D_GeomOnly"]["q25_auroc"]),
            "CL_C5_minus_GeomOnly": paired_boot_1d(per_c["WSSNet_CL_C5"]["q25_auroc"], per_c["WSSNet_CL_GeomOnly"]["q25_auroc"]),
        }
        print(f"  [VMR {cond_name:14s}] 0.5hNS={vmr_out[cond_name]['const_05h_ns']['q25_auroc']:.3f} | "
              f"LogGBR={vmr_out[cond_name]['spatial_loggbr']['q25_auroc']:.3f} | "
              f"3D-C5={vmr_out[cond_name]['UNet3D_C5']['q25_auroc']:.3f} | "
              f"CL-C5={vmr_out[cond_name]['WSSNet_CL_C5']['q25_auroc']:.3f}", flush=True)

    # VMR zero-shot global MAE & LOO-13 2-parameter recalibration
    vy = np.array(vmr_glob_y); vfd = np.array(vmr_glob_fd); vns = np.array(vmr_glob_ns05)
    vsph = np.array(vmr_glob_sphys); v3dc1 = np.array(vmr_glob_3dc1)
    def loo13_recal(x_arr):
        p = np.zeros_like(vy)
        lx = np.log(np.maximum(x_arr, 1e-4))[:, None]
        for i in range(len(vy)):
            tr = np.arange(len(vy)) != i
            p[i] = np.exp(C.ridge_apply(C.ridge_fit(lx[tr], np.log(np.maximum(vy[tr], 1e-4)), 1e-2), lx[i:i+1]))[0]
        return {
            "mae": round(float(np.mean(np.abs(p - vy))), 3),
            "r2": round(float(1.0 - np.sum((p - vy)**2) / np.sum((vy - vy.mean())**2)), 3),
            "rho": round(float(stats.spearmanr(vy, p)[0]), 3),
        }
    vmr_out["global_scale"] = {
        "zero_shot_fd_mae": round(float(np.mean(np.abs(vfd - vy))), 2),
        "zero_shot_ns05_mae": round(float(np.mean(np.abs(vns - vy))), 2),
        "zero_shot_sphys_mae": round(float(np.mean(np.abs(vsph - vy))), 2),
        "zero_shot_3dc1_mae": round(float(np.mean(np.abs(v3dc1 - vy))), 2),
        "loo13_recal_fd": loo13_recal(vfd),
        "loo13_recal_ns05": loo13_recal(vns),
        "loo13_recal_3dc1": loo13_recal(v3dc1),
    }

    # ------------------------------------------------------------------
    # PART 5: PROSPECTIVE IN VIVO FLOWMRI-NET (n=15, ALIGNED 3-SEED 3D U-NET)
    # ------------------------------------------------------------------
    print("\n[5/7] Prospective In Vivo FlowMRI-Net (n=15, aligned 3-seed 3D U-Net)...", flush=True)
    vols_iv = sorted(p.name for p in (FLOWMRI_ROOT / "philips_aorta").iterdir() if p.is_dir() and p.name.startswith("vol"))
    iv_sys_fd, iv_dia_fd, iv_sys_ns, iv_dia_ns, iv_sys_sphys, iv_dia_sphys = [], [], [], [], [], []
    iv_reg = {"lower": [], "mid": [], "arch": []}
    iv_acc = {acc: {m: {"nmae": [], "rho": [], "dice": [], "auroc": []}
                    for m in ["const05", "fd_s2", "C1", "C4", "C5"]} for acc in ["R8", "R16"]}
    perm_rhos, perm_aucs, zvel_rhos, zvel_aucs, geom_rhos, geom_aucs = [], [], [], [], [], []
    rng_p = np.random.default_rng(42)

    def run_3d_ens(tag, v_in, wc_mask):
        ml, ch_idx = nets_3d[tag]
        v_sub = v_in[ch_idx]; mc = len(ch_idx) - 2
        ps = []
        with torch.no_grad():
            for net, mu, std in ml:
                vn = (v_sub - mu[:, None, None, None]) / std[:, None, None, None]; vn[mc] = v_sub[mc]
                p = net(torch.from_numpy(vn[None]))[0].numpy()[wc_mask]
                ps.append(p / max(float(p.mean()), 1e-5))
        return np.mean(ps, axis=0)

    for vname in vols_iv:
        vdir = FLOWMRI_ROOT / "philips_aorta" / vname
        gt_im = np.load(vdir / "gt_imdata.npy", mmap_mode="r")
        seg = np.load(vdir / "segmentation_full.npy", mmap_mode="r")
        speeds = [float(np.mean(np.linalg.norm(decode_4pt_velocity(np.asarray(gt_im[:, t]))[1], axis=-1)[seg[..., t].astype(bool)]))
                  if seg[..., t].sum() >= 20 else 0.0 for t in range(gt_im.shape[1])]
        bt = int(np.argmax(speeds))
        dt = int(np.argmin([s if s > 0 else 1e9 for s in speeds]))

        for is_sys, tidx in [(True, bt), (False, dt)]:
            mask = seg[..., tidx].astype(bool)
            mag, u_cm = decode_4pt_velocity(np.asarray(gt_im[:, tidx]))
            cl_iv = compute_3d_classical_invivo(mag, u_cm, mask, sp_cm=SPACING_CM)
            fd_m = float(cl_iv["fd_mean"])
            ns_m = float(cl_iv["wss_ns"][cl_iv["wall"]].mean())
            phi_m = float(cl_iv["phi_mean"])
            wf_m = float(cl_iv["wflux_mean"])
            sp_val = float(np.exp(C.ridge_apply(sphys_full_b, np.array([[np.log(max(fd_m, 1e-4)), phi_m, wf_m]])))[0])
            if is_sys:
                iv_sys_fd.append(fd_m); iv_sys_ns.append(ns_m); iv_sys_sphys.append(sp_val)
            else:
                iv_dia_fd.append(fd_m); iv_dia_ns.append(ns_m); iv_dia_sphys.append(sp_val)

        # Peak systole 3D spatial maps (CS, R8, R16)
        mask = seg[..., bt].astype(bool)
        mag_cs, u_cs_cm = decode_4pt_velocity(np.asarray(gt_im[:, bt]))
        cl_cs = compute_3d_classical_invivo(mag_cs, u_cs_cm, mask, sp_cm=SPACING_CM)
        wall, dist = cl_cs["wall"], cl_cs["dist"]
        idx = np.argwhere(mask)
        lo, hi = np.maximum(idx.min(0) - 2, 0), np.minimum(idx.max(0) + 3, mask.shape)
        sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))
        wc = wall[sl]

        def make_v5(u_cm_arr):
            u_mps = (u_cm_arr / 100.0).astype(np.float32)
            return np.stack([u_mps[sl][..., 0], u_mps[sl][..., 1], u_mps[sl][..., 2], mask[sl].astype(np.float32), dist[sl]], axis=0)

        def calc_ns05_iv(u_cm_arr, dist_arr, w_mask):
            gx, gy, gz = np.gradient(dist_arr, SPACING_CM[0], axis=0), np.gradient(dist_arr, SPACING_CM[1], axis=1), np.gradient(dist_arr, SPACING_CM[2], axis=2)
            gn = np.sqrt(gx**2 + gy**2 + gz**2) + 1e-12
            nw = np.stack([gx/gn, gy/gn, gz/gn], axis=-1)[w_mask]
            uw = (u_cm_arr / 100.0)[w_mask]
            utan = np.linalg.norm(uw - np.sum(uw * nw, axis=-1, keepdims=True) * nw, axis=-1)
            return (MU * utan / (0.5 * 0.0025)).astype(np.float32)

        v5_cs = make_v5(u_cs_cm)
        ns05_cs = calc_ns05_iv(u_cs_cm, dist, wall)
        p_cs = {
            "const05": ns05_cs / max(float(ns05_cs.mean()), 1e-5),
            "fd_s2": gaussian_filter(cl_cs["wss_fd"], sigma=2.0)[wall],
            "C1": run_3d_ens("UNet3D_C1", v5_cs, wc),
            "C4": run_3d_ens("UNet3D_C4", v5_cs, wc),
            "C5": run_3d_ens("UNet3D_C5", v5_cs, wc),
        }
        p_cs["fd_s2"] = p_cs["fd_s2"] / max(float(p_cs["fd_s2"].mean()), 1e-5)

        # Regional systolic C5 WSS
        zz = np.argwhere(wc)[:, 2].astype(np.float64)
        q33, q67 = np.percentile(zz, [33.3, 66.7])
        c5_pa = iv_sys_sphys[-1] * p_cs["C5"]
        iv_reg["lower"].append(float(c5_pa[zz <= q33].mean()))
        iv_reg["mid"].append(float(c5_pa[(zz > q33) & (zz <= q67)].mean()))
        iv_reg["arch"].append(float(c5_pa[zz > q67].mean()))

        # Velocity-permuted, zero-velocity, and dedicated GeomOnly controls
        v5_p = v5_cs.copy()
        li, lj, lk = np.nonzero(v5_cs[3] > 0.5)
        perm = rng_p.permutation(len(li))
        for c in range(3):
            v5_p[c, li, lj, lk] = v5_cs[c, li, lj, lk][perm]
        v5_z = v5_cs.copy(); v5_z[:3] = 0.0
        mp1 = per_aorta_metrics(p_cs["C5"], run_3d_ens("UNet3D_C5", v5_p, wc))
        mz1 = per_aorta_metrics(p_cs["C5"], run_3d_ens("UNet3D_C5", v5_z, wc))
        mg1 = per_aorta_metrics(p_cs["C5"], run_3d_ens("UNet3D_GeomOnly", v5_cs, wc))
        perm_rhos.append(mp1["spearman_rho"]); perm_aucs.append(mp1["q25_auroc"])
        zvel_rhos.append(mz1["spearman_rho"]); zvel_aucs.append(mz1["q25_auroc"])
        geom_rhos.append(mg1["spearman_rho"]); geom_aucs.append(mg1["q25_auroc"])

        # Prospective R8 / R16 vs Dense CS on median sagittal plane x_med (matching FlowMRI-Net cache)
        mass_x = mask.sum(axis=(1, 2))
        x_med = int(np.searchsorted(np.cumsum(mass_x), 0.5 * mass_x.sum()))
        wall_plane = wall[x_med]
        if wall_plane.sum() >= 15:
            # Build 3D maps for CS on full volume to slice at x_med
            def full_3d_from_wall(vals_w):
                arr = np.zeros(mask.shape, dtype=np.float32)
                arr[wall] = vals_w
                return arr
            cs_3d = {m: full_3d_from_wall(p_cs[m]) for m in p_cs}
            for acc in ["R8", "R16"]:
                ap = FLOWMRI_ROOT / "cache" / f"{vname}_{acc}_flowmri_net.npy"
                if not ap.exists():
                    continue
                acc_im = np.load(ap, mmap_mode="r")
                mag_a, u_a_cm = decode_4pt_velocity(np.asarray(acc_im[:, bt]))
                u_emb = u_cs_cm.copy(); mag_emb = mag_cs.copy()
                for dx in (-1, 0, 1):
                    xi = int(np.clip(x_med + dx, 0, u_cs_cm.shape[0] - 1))
                    u_emb[xi] = u_a_cm; mag_emb[xi] = mag_a
                cl_a = compute_3d_classical_invivo(mag_emb, u_emb, mask, sp_cm=SPACING_CM)
                v5_a = make_v5(u_emb)
                ns05_a = calc_ns05_iv(u_emb, dist, wall)
                p_a = {
                    "const05": ns05_a / max(float(ns05_a.mean()), 1e-5),
                    "fd_s2": gaussian_filter(cl_a["wss_fd"], sigma=2.0)[wall],
                    "C1": run_3d_ens("UNet3D_C1", v5_a, wc),
                    "C4": run_3d_ens("UNet3D_C4", v5_a, wc),
                    "C5": run_3d_ens("UNet3D_C5", v5_a, wc),
                }
                p_a["fd_s2"] = p_a["fd_s2"] / max(float(p_a["fd_s2"].mean()), 1e-5)
                for m in p_a:
                    a_3d = full_3d_from_wall(p_a[m])
                    ref_p = cs_3d[m][x_med][wall_plane]
                    acc_p = a_3d[x_med][wall_plane]
                    mm = per_aorta_metrics(ref_p, acc_p)
                    iv_acc[acc][m]["nmae"].append(100.0 * float(np.mean(np.abs(acc_p - ref_p))) / max(float(ref_p.mean()), 1e-5))
                    iv_acc[acc][m]["rho"].append(mm["spearman_rho"])
                    iv_acc[acc][m]["dice"].append(mm["q25_dice"])
                    iv_acc[acc][m]["auroc"].append(mm["q25_auroc"])

    invivo_out = {
        "global_sys_dia": {
            "fd_raw": [round(float(np.mean(iv_sys_fd)), 3), round(float(np.mean(iv_dia_fd)), 3)],
            "const05_ns": [round(float(np.mean(iv_sys_ns)), 3), round(float(np.mean(iv_dia_ns)), 3)],
            "sphys_sys_mean_sd": [round(float(np.mean(iv_sys_sphys)), 3), round(float(np.std(iv_sys_sphys)), 3)],
            "sphys_dia_mean_sd": [round(float(np.mean(iv_dia_sphys)), 3), round(float(np.std(iv_dia_sphys)), 3)],
            "regional_sys_c5": {k: round(float(np.mean(v)), 3) for k, v in iv_reg.items()},
        },
        "acceleration": {
            acc: {
                m: {k: round(float(np.mean(v)), 4) for k, v in md.items()} for m, md in d_acc.items()
            } for acc, d_acc in iv_acc.items()
        },
        "paired_ci_c5_minus_fds2": {
            acc: {
                k: paired_boot_1d(iv_acc[acc]["C5"][k], iv_acc[acc]["fd_s2"][k])
                for k in ["nmae", "rho", "dice", "auroc"]
            } for acc in ["R8", "R16"]
        },
        "controls": {
            "C5_vs_permuted_vel": {"rho": round(float(np.mean(perm_rhos)), 4), "auroc": round(float(np.mean(perm_aucs)), 4)},
            "C5_vs_zero_vel": {"rho": round(float(np.mean(zvel_rhos)), 4), "auroc": round(float(np.mean(zvel_aucs)), 4)},
            "C5_vs_GeomOnly": {"rho": round(float(np.mean(geom_rhos)), 4), "auroc": round(float(np.mean(geom_aucs)), 4)},
        },
    }
    print(f"  In Vivo Sys={invivo_out['global_sys_dia']['sphys_sys_mean_sd'][0]:.2f} Pa, "
          f"Dia={invivo_out['global_sys_dia']['sphys_dia_mean_sd'][0]:.2f} Pa | "
          f"R8 C5 NMAE={invivo_out['acceleration']['R8']['C5']['nmae']:.1f}%, AUC={invivo_out['acceleration']['R8']['C5']['auroc']:.3f} | "
          f"R16 C5 NMAE={invivo_out['acceleration']['R16']['C5']['nmae']:.1f}%, AUC={invivo_out['acceleration']['R16']['C5']['auroc']:.3f}", flush=True)

    # ------------------------------------------------------------------
    # PART 6: ALIGNED 3D SPATIAL TAWSS (33 BGS, 429 VOLS, OOF!)
    # ------------------------------------------------------------------
    print("\n[6/7] Evaluating aligned 3D spatial TAWSS (33 bgs, 429 vols, strictly OOF)...", flush=True)
    mp_npz = np.load(RES / "aligned_multiphase_33bg_429.npz", allow_pickle=True)
    mp_subjs = list(mp_npz["subjects"])
    mp_bgs = list(mp_npz["backgrounds"])
    w_pt = mp_npz["w_pt"]
    S_fl = mp_npz["S_full_log"]  # (33, 13)

    def load_oof_3d_ens(tag, bg_name):
        fi = bg_to_fold[bg_name]
        ml = []
        for sd in SEEDS:
            sd_cpu, mu, std = fold_models_3d[(tag, sd, fi)]
            net = WSSNet3D(in_ch=5, base_ch=12)
            net.load_state_dict({k: torch.from_numpy(v) for k, v in sd_cpu.items()})
            net.eval()
            ml.append((net, mu, std))
        return ml

    tawss_pa = {m: {} for m in ["raw_fd", "const05_ns", "c1_standalone", "c1_posthoc", "c5_primary"]}
    for i, (s, bg) in enumerate(zip(mp_subjs, mp_bgs)):
        wc = mp_npz[f"{s}_wall"].astype(bool)
        vols13 = mp_npz[f"{s}_vols"]   # (13, 5, X, Y, Z)
        y13 = mp_npz[f"{s}_y"]         # (13, N)
        fd13 = mp_npz[f"{s}_fd"]
        ns13 = mp_npz[f"{s}_ns05"]

        y_tawss = np.tensordot(w_pt, y13, axes=(0, 0))
        fd_tawss = np.tensordot(w_pt, fd13, axes=(0, 0))
        ns_tawss = np.tensordot(w_pt, ns13, axes=(0, 0))

        ml_c1 = load_oof_3d_ens("UNet3D_C1", bg)
        ml_c5 = load_oof_3d_ens("UNet3D_C5", bg)
        c1_std_13, c1_ph_13, c5_13 = [], [], []
        with torch.no_grad():
            for k in range(len(w_pt)):
                v5 = vols13[k]
                p1_raw, p1_n, p5_n = [], [], []
                for net, mu, std in ml_c1:
                    vn = (v5 - mu[:, None, None, None]) / std[:, None, None, None]; vn[3] = v5[3]
                    p = net(torch.from_numpy(vn[None]))[0].numpy()[wc]
                    p1_raw.append(p)
                    p1_n.append(S_fl[i, k] * (p / max(float(p.mean()), 1e-5)))
                for net, mu, std in ml_c5:
                    vn = (v5 - mu[:, None, None, None]) / std[:, None, None, None]; vn[3] = v5[3]
                    p = net(torch.from_numpy(vn[None]))[0].numpy()[wc]
                    p5_n.append(S_fl[i, k] * (p / max(float(p.mean()), 1e-5)))
                c1_std_13.append(np.mean(p1_raw, axis=0))
                c1_ph_13.append(np.mean(p1_n, axis=0))
                c5_13.append(np.mean(p5_n, axis=0))
        c1_std_tw = np.tensordot(w_pt, np.stack(c1_std_13, 0), axes=(0, 0))
        c1_ph_tw = np.tensordot(w_pt, np.stack(c1_ph_13, 0), axes=(0, 0))
        c5_tw = np.tensordot(w_pt, np.stack(c5_13, 0), axes=(0, 0))

        for mname, pred_tw in [
            ("raw_fd", fd_tawss), ("const05_ns", ns_tawss),
            ("c1_standalone", c1_std_tw), ("c1_posthoc", c1_ph_tw), ("c5_primary", c5_tw),
        ]:
            tawss_pa[mname][s] = per_aorta_metrics(y_tawss, pred_tw)

    tawss33_out = {
        m: {
            "mae_mean": round(float(np.mean([tawss_pa[m][s]["mae"] for s in mp_subjs])), 4),
            "mae_sd": round(float(np.std([tawss_pa[m][s]["mae"] for s in mp_subjs])), 4),
            "rho": round(float(np.mean([tawss_pa[m][s]["spearman_rho"] for s in mp_subjs])), 4),
            "dice": round(float(np.mean([tawss_pa[m][s]["q25_dice"] for s in mp_subjs])), 4),
            "auroc": round(float(np.mean([tawss_pa[m][s]["q25_auroc"] for s in mp_subjs])), 4),
        } for m in tawss_pa
    }
    tawss33_out["paired_ci_c5_minus_c1_posthoc"] = {
        k: paired_boot_1d([tawss_pa["c5_primary"][s][k] for s in mp_subjs], [tawss_pa["c1_posthoc"][s][k] for s in mp_subjs])
        for k in ["mae", "spearman_rho", "q25_dice", "q25_auroc"]
    }
    print(f"  3D TAWSS-33: RawFD={tawss33_out['raw_fd']['mae_mean']:.3f} | 0.5hNS={tawss33_out['const05_ns']['mae_mean']:.3f} | "
          f"C1-PH={tawss33_out['c1_posthoc']['mae_mean']:.3f} | C5={tawss33_out['c5_primary']['mae_mean']:.3f} "
          f"(AUC {tawss33_out['c5_primary']['auroc']:.3f})", flush=True)

    # ------------------------------------------------------------------
    # PART 7: 12-AORTA PERTURBATIONS & 33-BG BOX-AVG CFD (STRICTLY OOF!)
    # ------------------------------------------------------------------
    print("\n[7/7] Evaluating 12-aorta perturbations & 33-bg Box-Avg CFD (strictly OOF)...", flush=True)
    # Fit 11-fold S_phys models for OOF perturbation global scale
    sphys_fold_b = {}
    for fi, fbgs in enumerate(folds):
        tr = ~np.isin(b_arr, fbgs)
        sphys_fold_b[fi] = C.ridge_fit(X_log4[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1.0)

    p_npz = np.load(RES / "aligned_perturb_12.npz", allow_pickle=True)
    p_subjs = list(p_npz["subjects"])
    p_bgs = list(p_npz["backgrounds"])
    p_yglob = p_npz["y_glob"]
    p_conds = ["nominal", "venc_450", "venc_150", "snr_20", "snr_10", "snr_5", "mask_erode", "mask_dilate"]
    perturb12_out = {}
    for cn in p_conds:
        g_preds, sp_maes, sp_rhos, sp_aucs = [], [], [], []
        for i, (s, bg) in enumerate(zip(p_subjs, p_bgs)):
            fi = bg_to_fold[bg]
            meta = p_npz[f"{s}_{cn}_meta"]
            sg = float(np.exp(C.ridge_apply(sphys_fold_b[fi], np.array([[np.log(max(float(meta[0]), 1e-4)), float(meta[1]), float(meta[2])]])))[0])
            g_preds.append(sg)
            v5 = p_npz[f"{s}_{cn}_vol"]
            wc = p_npz[f"{s}_{cn}_wall"].astype(bool)
            yw = p_npz[f"{s}_{cn}_y"]
            ml_c5 = load_oof_3d_ens("UNet3D_C5", bg)
            ps = []
            with torch.no_grad():
                for net, mu, std in ml_c5:
                    vn = (v5 - mu[:, None, None, None]) / std[:, None, None, None]; vn[3] = v5[3]
                    p = net(torch.from_numpy(vn[None]))[0].numpy()[wc]
                    ps.append(sg * (p / max(float(p.mean()), 1e-5)))
            mm = per_aorta_metrics(yw, np.mean(ps, axis=0))
            sp_maes.append(mm["mae"]); sp_rhos.append(mm["spearman_rho"]); sp_aucs.append(mm["q25_auroc"])
        gp = np.array(g_preds)
        perturb12_out[cn] = {
            "glob_mae": round(float(np.mean(np.abs(gp - p_yglob))), 4),
            "glob_rho": round(float(stats.spearmanr(p_yglob, gp)[0]), 4),
            "vox_mae": round(float(np.mean(sp_maes)), 4),
            "spat_rho": round(float(np.mean(sp_rhos)), 4),
            "q25_auroc": round(float(np.mean(sp_aucs)), 4),
        }
    print("  Perturb12 Nominal:", perturb12_out["nominal"], "| VENC150:", perturb12_out["venc_150"], "| Dilate:", perturb12_out["mask_dilate"], flush=True)

    # 33-bg Box-Avg 4x4x4 CFD vs Dual-VENC MRI (strictly OOF 3D C5 vs Const-0.5h NS)
    bx_npz = np.load(RES / "aligned_boxavg_33bg.npz", allow_pickle=True)
    bx_subjs = list(bx_npz["subjects"]); bx_bgs = list(bx_npz["backgrounds"])
    bx_3d_aucs, dual_3d_aucs, bx_ns_aucs, dual_ns_aucs = [], [], [], []
    for s, bg in zip(bx_subjs, bx_bgs):
        v5 = bx_npz[f"{s}_vol"]; wc = bx_npz[f"{s}_wall"].astype(bool); yw = bx_npz[f"{s}_y"]
        ml_c5 = load_oof_3d_ens("UNet3D_C5", bg)
        ps = []
        with torch.no_grad():
            for net, mu, std in ml_c5:
                vn = (v5 - mu[:, None, None, None]) / std[:, None, None, None]; vn[3] = v5[3]
                p = net(torch.from_numpy(vn[None]))[0].numpy()[wc]
                ps.append(p / max(float(p.mean()), 1e-5))
        bx_3d_aucs.append(per_aorta_metrics(yw, np.mean(ps, axis=0))["q25_auroc"])
        dual_3d_aucs.append(u3d_pa_ens["UNet3D_C5"][s]["q25_auroc"])
        bx_ns_aucs.append(per_aorta_metrics(yw, bx_npz[f"{s}_ns05"])["q25_auroc"])
        dual_ns_aucs.append(per_aorta_metrics(y_trues[s], sp["ns05"][sp_idx[s]])["q25_auroc"])
    boxavg33_out = {
        "dual_3d_c5_auroc": round(float(np.mean(dual_3d_aucs)), 4),
        "boxavg_3d_c5_auroc": round(float(np.mean(bx_3d_aucs)), 4),
        "dual_05h_ns_auroc": round(float(np.mean(dual_ns_aucs)), 4),
        "boxavg_05h_ns_auroc": round(float(np.mean(bx_ns_aucs)), 4),
    }
    print("  Box-Avg 33-bg:", boxavg33_out, flush=True)

    out = {
        "seeds": list(SEEDS),
        "spatial_loggbr_aligned": {"standalone": loggbr_sum, "with_sphys": loggbr_sphys_sum},
        "wssnet_cl_3seed_c1c5": cl_summary,
        "unet3d_3seed_c1c5": u3d_summary,
        "paired_33bg_ci": paired_33bg,
        "scale_head_ablation_s11": scale_ablation,
        "c5_voxel_uq_90": c5_vox_uq,
        "vmr_zero_shot_all": vmr_out,
        "invivo_flowmri_3seed": invivo_out,
        "tawss_33bg_spatial_3seed": tawss33_out,
        "perturb_12_3seed": perturb12_out,
        "boxavg_33bg_3seed": boxavg33_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RES / "exp16_aligned_3seed_complete.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL DONE exp16 in {out['elapsed_s']}s! Saved exp16_aligned_3seed_complete.json", flush=True)


if __name__ == "__main__":
    main()
