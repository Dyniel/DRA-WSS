"""Evaluation metrics and anatomy-clustered paired bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from scipy import stats

MU = 0.004
SEEDS = [42, 137, 2025]


def fast_auroc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true_bin, dtype=bool)
    n1 = int(np.sum(y))
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = stats.rankdata(np.asarray(y_score, dtype=np.float64))
    return float((np.sum(ranks[y]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def per_aorta_metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - yt.mean())**2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    rho = float(stats.spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0
    qt = yt <= np.quantile(yt, 0.25)
    qp = yp <= np.quantile(yp, 0.25)
    dice = float(2.0 * np.sum(qt & qp) / max(np.sum(qt) + np.sum(qp), 1))
    auc = fast_auroc(qt, -yp)
    return {"mae": mae, "r2": r2, "spearman_rho": rho, "q25_dice": dice, "q25_auroc": auc}


def clustered_paired_bootstrap(
    per_s_a: dict,
    per_s_b: dict,
    subjs: list[str],
    bgs: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    uniq_bgs = sorted(set(bgs))
    bg_to_s = {b: [s for s, bg in zip(subjs, bgs) if bg == b] for b in uniq_bgs}
    metrics = ["mae", "spearman_rho", "q25_dice", "q25_auroc"]
    bg_diffs = {
        m: np.array([np.mean([per_s_a[s][m] - per_s_b[s][m] for s in bg_to_s[b]]) for b in uniq_bgs])
        for m in metrics
    }
    bg_w = np.array([len(bg_to_s[b]) for b in uniq_bgs], dtype=float)
    out = {}
    for m in metrics:
        pt = float(np.mean([per_s_a[s][m] - per_s_b[s][m] for s in subjs]))
        idx = rng.integers(0, len(uniq_bgs), size=(n_boot, len(uniq_bgs)))
        w_b = bg_w[idx]
        d_b = bg_diffs[m][idx]
        boots = np.sum(w_b * d_b, axis=1) / np.sum(w_b, axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out[m] = {
            "diff": round(pt, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "significant": bool((lo > 0) or (hi < 0)),
        }
    return out


def paired_boot_1d(
    a: np.ndarray,
    b: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    pt = float(np.mean(diff))
    if groups is None:
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boots = diff[idx].mean(axis=1)
    else:
        ug = sorted(set(groups))
        g_idx = [np.nonzero(groups == g)[0] for g in ug]
        g_means = np.array([diff[ix].mean() for ix in g_idx])
        g_w = np.array([len(ix) for ix in g_idx], dtype=float)
        idx = rng.integers(0, len(ug), size=(n_boot, len(ug)))
        boots = np.sum(g_w[idx] * g_means[idx], axis=1) / np.sum(g_w[idx], axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "diff": round(pt, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "significant": bool(lo > 0 or hi < 0),
    }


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
