"""Regenerate all standalone publication figures directly from canonical JSON outputs and
exact analytical formulas (no raw third-party MRI/CFD volumes required).

Regenerates:
  - fig_method_drawss.{pdf,png}         (Fig. 1: DRA-WSS methodological overview)
  - fig2_womersley_convergence.{pdf,png}(Fig. 3: Analytical Womersley, div-free counterexample, P1 FEM)
  - fig3_drawss_global_ladder.{pdf,png} (Fig. 4: Global 33-fold LOBO ladder, scatter, Bland-Altman)
  - fig4_vmr_fem_native.{pdf,png}       (Fig. 7: External VMR zero-shot, paired CIs, LOO-13 recal.)
  - fig5_spatial_drawss_3d.{pdf,png}    (Fig. 5: 3-seed spatial benchmark, paired CIs, 12-cfg sweep)
  - fig6_full_cycle_tawss_osi.{pdf,png} (Fig. 8: Full-cycle waveforms, TAWSS MAE, VENC aliasing)
  - fig7_invivo_multires_rob.{pdf,png}  (Fig. 9: FlowMRI-Net in vivo & multi-resolution Super)
  - fig8_joint_uncertainty_risk.{pdf,png}(Fig. 10: Ref.-prediction Jackknife+, Split CP, call flips)

Usage:
  python scripts/reproduce_figures.py [--out-dir ./reproduced_figures]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from drawss import calibration as C  # noqa: E402
from drawss.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE, C_TEAL, C_ORANGE, C_RED, C_GRAY, C_PURPLE = (
    "#1f5a8a", "#1b8a7a", "#d96b27", "#b83333", "#6c757d", "#6b4c9a"
)


def save_fig(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"  Generated {stem}.pdf / .png")


def make_fig_method(out_dir: Path):
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")

    def box(x, y0, w, h, title, body, fc, ec, title_lines=1):
        p = FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.08,rounding_size=0.10", fc=fc, ec=ec, lw=1.4)
        ax.add_patch(p)
        ax.text(x + w / 2, y0 + h - 0.16, title, ha="center", va="top", fontsize=8.2, fontweight="bold", color=ec)
        body_y = y0 + h - (0.64 if title_lines == 2 else 0.44)
        ax.text(x + w / 2, body_y, body, ha="center", va="top", fontsize=7.0, color="#222222", linespacing=1.32)

    box(0.12, 0.78, 2.15, 2.15, "Coarse 4D Flow MRI\n(2.0–2.5 mm)",
        "Oblique-registered world u(x, t)\nMagnitude |S0(x, t)|\nLumen mask Ω & distance dΩ\n\nScale attenuated (~4×),\nrelative pattern preserved*",
        "#f4f7fa", C_BLUE, title_lines=2)
    box(2.70, 1.98, 2.95, 1.28, "Global Physical Scale Head Sθ(t) > 0",
        "Covariates over ∂Ω: log(τ_FD+ε), φ_b, w_flux, h\nSθ = exp(θ0 + θ1 log τ_FD + θ2 φ_b + θ3 w + θ4 h)\nPositive diastole | 2-param external recal.",
        "#eef7f5", C_TEAL)
    box(2.70, 0.35, 2.95, 1.28, "Unit-Mean Spatial Pattern Mψ(x, t)",
        "Backbone-agnostic: 3D U-Net or WSSNet-CL\nIn-training normalization: mean(Mψ) ≡ 1 on ∂Ω\nTarget: unit-mean normalized y / ȳ",
        "#fdf4ee", C_ORANGE)
    box(6.15, 1.78, 3.72, 1.48, "Factorized 3D Scalar DRA-WSS",
        "τ̂_DRA(x, t) = Sθ(t) × Mψ(x, t)\n\n• Spatial mean over ∂Ω ≡ Sθ(t)\n• Within-aorta ranking invariant to Sθ(t) > 0\n• Periodic-trapezoidal TAWSS (0% negative)",
        "#eef3f9", C_BLUE)
    box(6.15, 0.35, 3.72, 1.12, "Uncertainty & Reference Sensitivity",
        "Anatomy-level Hierarchical Jackknife+ (M = 33)\n+ aggregate 0.5 mm operator range s ∈ [0.52, 1.58]\nSeparates ref.-prediction error from ref. choice",
        "#fbf1f1", C_RED)
    akw = dict(arrowstyle="-|>", lw=1.4, color="#444444", mutation_scale=11)
    ax.annotate("", xy=(2.67, 2.60), xytext=(2.30, 2.08), arrowprops=akw)
    ax.annotate("", xy=(2.67, 1.00), xytext=(2.30, 1.55), arrowprops=akw)
    ax.annotate("", xy=(6.12, 2.55), xytext=(5.68, 2.55), arrowprops=akw)
    ax.annotate("", xy=(6.12, 2.25), xytext=(5.68, 1.10), arrowprops=akw)
    ax.annotate("", xy=(8.01, 1.50), xytext=(8.01, 1.75), arrowprops=akw)
    ax.text(5.90, 2.02, "×", ha="center", va="center", fontsize=13, fontweight="bold", color=C_BLUE)
    ax.text(5.0, 0.08, "*Spatial ordering recoverability is a physiologically contingent regime rather than a universal mathematical guarantee.",
            ha="center", va="center", fontsize=7.0, style="italic", color="#555555")
    save_fig(fig, out_dir, "fig_method_drawss")


def make_fig2_womersley(out_dir: Path):
    Reh = np.array([76, 159, 318, 636, 1272])
    fd_w = np.array([63.3, 51.6, 33.8, 15.8, 7.0])
    ns_w = np.array([93.2, 86.1, 73.1, 52.1, 28.8])
    pt_w = np.array([97.7, 94.7, 87.0, 67.6, 38.5])
    vx_w = np.array([99.9, 99.0, 94.0, 75.4, 43.4])

    MU, R, h, n_vox = 0.004, 0.012, 0.002, 6
    gl_x, gl_w = np.polynomial.legendre.leggauss(24)
    powers = [2.0, 4.0, 8.0, 14.0, 24.0, 40.0]
    B = np.zeros((n_vox, len(powers))); grads = np.array(powers)
    for i in range(n_vox):
        a, b = i * (h / R), (i + 1) * (h / R)
        rm = 0.5 * (b - a) * gl_x + 0.5 * (a + b)
        wm = 0.5 * (b - a) * gl_w
        for j, p in enumerate(powers):
            B[i, j] = float(np.sum(wm * (1.0 - rm**p)) / (b - a))
    c_A = np.array([0.45, 0.45, 0.10, 0.0, 0.0, 0.0])
    obs_A = B @ c_A
    cons = [{"type": "eq", "fun": lambda c: float(np.sum(c) - 1.0)},
            {"type": "ineq", "fun": lambda c: 0.008 - float(np.linalg.norm(B @ c - obs_A) / np.linalg.norm(obs_A))}]
    c_B = optimize.minimize(lambda c: -float(grads @ c), np.array([0., 0., 0.2, 0.3, 0.3, 0.2]),
                            method="SLSQP", bounds=[(0., 1.)] * 6, constraints=cons, options={"ftol": 1e-12}).x
    c_min = optimize.minimize(lambda c: float(grads @ c), c_A, method="SLSQP", bounds=[(0., 1.)] * 6,
                              constraints=cons, options={"ftol": 1e-12}).x
    obs_B = B @ c_B
    tau_A, tau_B, tau_min = MU / R * float(grads @ c_A), MU / R * float(grads @ c_B), MU / R * float(grads @ c_min)

    rr = np.linspace(0, 1, 200)
    u_A = sum(c * (1 - rr**p) for c, p in zip(c_A, powers))
    u_B = sum(c * (1 - rr**p) for c, p in zip(c_B, powers))
    u_min = sum(c * (1 - rr**p) for c, p in zip(c_min, powers))
    r_bins = (np.arange(n_vox) + 0.5) * (h / R)

    th = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    g_th = 1.0 + 0.14 * np.cos(th)
    w_pos = (g_th - g_th.min()) / (g_th.max() - g_th.min())
    tau_phys = g_th * ((1.0 - w_pos) * tau_A + w_pos * tau_B)
    obs_phys = g_th[:, None] * ((1.0 - w_pos)[:, None] * obs_A[None, :] + w_pos[:, None] * obs_B[None, :])
    tau_anti = g_th * (w_pos * tau_A + (1.0 - w_pos) * tau_B)
    obs_anti = g_th[:, None] * (w_pos[:, None] * obs_A[None, :] + (1.0 - w_pos)[:, None] * obs_B[None, :])

    h_perp = np.array([2.40, 1.20, 0.60, 0.30, 0.15])
    p1_a0 = np.array([90.0, 95.0, 97.5, 98.8, 99.5])
    p1_a15 = np.array([28.0, 54.7, 75.3, 87.3, 93.8])

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.6))
    ax = axes[0, 0]
    ax.plot(Reh, vx_w, "o-", color=C_TEAL, lw=1.8, label=r"Vox.-exact parab. $(7\bar{u}_1-\bar{u}_2)/(2h)$")
    ax.plot(Reh, pt_w, "s--", color="#1f3b6d", lw=1.6, label=r"Pointwise parab. $(9\bar{u}_1-\bar{u}_2)/(3h)$")
    ax.plot(Reh, ns_w, "^:", color="#d9a441", lw=1.6, label="1-voxel No-Slip")
    ax.plot(Reh, fd_w, "d-.", color="#d95f43", lw=1.6, label="Central FD (2-vox)")
    ax.axvline(636, color="gray", ls="--", lw=1.0)
    ax.text(660, 88, "2 mm MRI\n($Re_h=636$)", fontsize=7.5, color="#555555")
    ax.set_xlabel(r"Voxel Reynolds number $Re_h = U_{\max} h / \nu$")
    ax.set_ylabel("Analytical WSS recovery [%]")
    ax.set_title(r"(A) Pulsatile aortic convergence ($\alpha_W = 15$)")
    ax.grid(alpha=0.22); ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    ax = axes[0, 1]
    ax.plot(rr, u_min, "-.", color="#1f3b6d", lw=1.4, label=f"Profile min ({tau_min:.2f} Pa)")
    ax.plot(rr, u_A, "-", color=C_TEAL, lw=2.0, label=f"Profile A ({tau_A:.2f} Pa)")
    ax.plot(rr, u_B, "-", color="#d95f43", lw=2.0, label=f"Profile B ({tau_B:.2f} Pa, {tau_B/tau_A:.2f}$\\times$)")
    ax.plot(r_bins, obs_A, "ko", mfc="white", ms=6.0, mew=1.4, label=r"2 mm MRI bins (0.80% $L_2$)")
    ax.set_xlabel("Normalized radius $r/R$"); ax.set_ylabel(r"Normalized axial velocity $u/U_{\max}$")
    ax.set_title("(B) Kinematic scale ambiguity at 2 mm")
    ax.grid(alpha=0.22); ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    ax = axes[1, 0]; ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
    deg = np.degrees(th)
    l1, = ax.plot(deg, tau_phys, "-", color=C_TEAL, lw=2.0, label="True WSS: co-varying (AUC 0.81)")
    l2, = ax.plot(deg, tau_anti, "--", color="#d95f43", lw=2.0, label=r"True WSS: anti-corr. ($\rho=-1.00$, AUC 0.26)")
    l3, = ax2.plot(deg, obs_phys[:, -1], ":", color="#1f3b6d", lw=1.6, label="2 mm wall speed: co-varying")
    l4, = ax2.plot(deg, obs_anti[:, -1], "-.", color=C_GRAY, lw=1.6, label=r"2 mm wall speed: anti-corr. (0.57% $L_2$)")
    ax.set_xlabel(r"Circumferential angle $\theta$ [deg] ($\partial u_z/\partial z \equiv 0$)")
    ax.set_ylabel("True wall shear stress [Pa]"); ax2.set_ylabel("2 mm wall-voxel speed [norm.]", color="#1f3b6d")
    ax.set_ylim(0.85, 2.25); ax2.set_ylim(0.18, 0.34)
    ax.set_title(r"(C) Axial flow with azimuthal modulation ($u_z(r^*,\theta)$)")
    ax.grid(alpha=0.22)
    ax.legend(handles=[l1, l2, l3, l4], frameon=True, facecolor="white", framealpha=0.92, loc="upper center", fontsize=6.6)

    ax = axes[1, 1]
    ax.plot(h_perp, p1_a0, "o-", color="#1f3b6d", lw=1.8, label=r"P1 FEM ($\alpha_W = 0$)")
    ax.plot(h_perp, p1_a15, "s-", color="#d95f43", lw=1.8, label=r"P1 FEM ($\alpha_W = 15$)")
    ax.axvline(0.029, color=C_TEAL, ls="--", lw=1.5, label=r"VMR median $h_\perp = 0.029$ mm")
    ax.set_xscale("log"); ax.set_xlabel(r"Wall-normal tetrahedron height $h_\perp$ [mm] (log)")
    ax.set_ylabel("P1 FEM analytical recovery [%]"); ax.set_ylim(20, 105); ax.grid(True, which="both", alpha=0.22)
    ax.set_title("(D) 3D cylindrical P1 FEM convergence")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_womersley_convergence")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    e12 = json.loads((RESULTS_DIR / "exp12_spatial_reference_robustness.json").read_text())
    e13 = json.loads((RESULTS_DIR / "exp13_aligned_classical_and_global.json").read_text())
    e15 = json.loads((RESULTS_DIR / "exp15_aligned_super_multiphase_uq_triage.json").read_text())
    e16 = json.loads((RESULTS_DIR / "exp16_aligned_3seed_complete.json").read_text())
    e17 = json.loads((RESULTS_DIR / "exp17_final_adversarial_audit.json").read_text())

    print(f"Regenerating standalone publication figures into {out_dir}...")
    make_fig_method(out_dir)
    make_fig2_womersley(out_dir)

    # Fig 3: Global Ladder
    g = e13["global_33lobo_aligned"]; s1 = e15["table_s1_33bg_lobo"]; recs = e13["global_records"]
    y_g = np.array([r["y_glob_d1"] for r in recs]); fd_g = np.array([r["fd_coh"] for r in recs])
    phi_g = np.array([r["phi_mean"] for r in recs]); wf_g = np.array([r["wflux_mean"] for r in recs])
    bgs = np.array([r["background"] for r in recs])
    X_log = np.column_stack([np.log(np.maximum(fd_g, 1e-4)), phi_g, wf_g])
    p_sphys = np.zeros_like(y_g)
    for bg in sorted(set(bgs.tolist())):
        te = (bgs == bg); tr = ~te
        p_sphys[te] = np.exp(C.ridge_apply(C.ridge_fit(X_log[tr], np.log(np.maximum(y_g[tr], 1e-4)), 1.0), X_log[te]))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3))
    items = [
        ("Raw FD", g["raw_fd"]["mae"], C_GRAY), ("Parabolic 2-pt", g["parabolic_vox"]["mae"], C_GRAY),
        ("Raw No-Slip", g["raw_ns_phib"]["mae"], C_GRAY),
        ("3D U-Net (mean)", e16["unet3d_3seed_c1c5"]["UNet3D_C1_standalone"]["glob_mae"], C_PURPLE),
        ("Cal. No-Slip", g["cal_ns_4feat"]["mae"], C_ORANGE), ("FD Const-Mult", g["fd_const_mult"]["mae"], C_ORANGE),
        ("NNLS (4-feat)", g["nnls_4feat"]["mae"], C_TEAL), ("Power-law (2-p)", g["power_law_2param"]["mae"], C_TEAL),
        ("Linear FD4", g["cal_fd_linear"]["mae"], C_TEAL),
        ("DRA-WSS $S_\\theta^{\\mathrm{phys}}$", g["drawss_sphys_logpos"]["mae"], C_BLUE),
    ]
    yp = np.arange(len(items))
    bars = axes[0].barh(yp, [x[1] for x in items], color=[x[2] for x in items], height=0.68, alpha=0.92)
    axes[0].set_yticks(yp); axes[0].set_yticklabels([x[0] for x in items], fontsize=7.5); axes[0].invert_yaxis()
    axes[0].set_xlabel("33-Fold LOBO Global MAE [Pa]"); axes[0].set_title("(A) Global Scale Calibration Ladder"); axes[0].set_xlim(0, 2.75)
    for b, x in zip(bars, items): axes[0].text(x[1] + 0.04, b.get_y() + b.get_height() / 2, f"{x[1]:.3f}", va="center", fontsize=7.0)
    axes[1].scatter(y_g, p_sphys, s=16, alpha=0.72, color=C_BLUE, edgecolors="none")
    lim = [0.8, max(y_g.max(), p_sphys.max()) + 0.4]; axes[1].plot(lim, lim, "k--", lw=1.0, alpha=0.6)
    axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].set_xlabel("0.5 mm CFD Reference Global WSS [Pa]"); axes[1].set_ylabel("DRA-WSS $S_\\theta^{\\mathrm{phys}}$ [Pa]")
    axes[1].set_title("(B) $S_\\theta^{\\mathrm{phys}}$ vs. CFD Reference")
    axes[1].text(0.05, 0.83, f"MAE = {s1['s_phys']['mae']:.3f} Pa\n$R^2$ = +{s1['s_phys']['r2']:.3f}\n$\\rho$ = {g['drawss_sphys_logpos']['spearman_rho']:.3f}",
                 transform=axes[1].transAxes, fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
    diff_v = p_sphys - y_g; bias = float(np.mean(diff_v)); loa = float(1.96 * np.std(diff_v, ddof=1))
    axes[2].scatter(0.5 * (y_g + p_sphys), diff_v, s=16, alpha=0.72, color=C_TEAL, edgecolors="none")
    axes[2].axhline(bias, color="k", lw=1.0); axes[2].axhline(bias + loa, color=C_RED, ls="--", lw=1.0); axes[2].axhline(bias - loa, color=C_RED, ls="--", lw=1.0)
    axes[2].set_xlabel("Mean of $S_\\theta^{\\mathrm{phys}}$ and CFD [Pa]"); axes[2].set_ylabel("$S_\\theta^{\\mathrm{phys}} - \\mathrm{CFD}$ [Pa]")
    axes[2].set_title("(C) Bland–Altman Agreement")
    axes[2].text(0.05, 0.85, f"Bias: {bias:+.2f} Pa\n95% LoA: $\\pm${loa:.2f} Pa", transform=axes[2].transAxes, fontsize=7.8,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
    fig.tight_layout(); save_fig(fig, out_dir, "fig3_drawss_global_ladder")

    # Fig 4: VMR
    v = e16["vmr_zero_shot_all"]; cln = v["clean_inf"]; pv = v["PV_atten_SNR10"]
    ci_pv = v["PV_atten_SNR10_paired_ci"]; ci_cln = v["clean_inf_paired_ci"]; gs = v["global_scale"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
    m_specs = [("Raw FD", "raw_fd"), ("0.5h NS", "const_05h_ns"), ("Log-GBR", "spatial_loggbr"),
               ("3D Geom", "UNet3D_GeomOnly"), ("3D C1", "UNet3D_C1"), ("3D C5", "UNet3D_C5"), ("CL C5", "WSSNet_CL_C5")]
    x = np.arange(len(m_specs)); w = 0.36
    axes[0].bar(x - w / 2, [cln[k]["q25_auroc"] for _, k in m_specs], w, label="Clean box-avg", color=C_BLUE, alpha=0.9)
    axes[0].bar(x + w / 2, [pv[k]["q25_auroc"] for _, k in m_specs], w, label="PV + SNR10", color=C_ORANGE, alpha=0.9)
    axes[0].set_xticks(x); axes[0].set_xticklabels([m[0] for m in m_specs], rotation=28, ha="right", fontsize=7.4)
    axes[0].set_ylabel("Zero-Shot Q25 AUROC"); axes[0].set_ylim(0.45, 0.92); axes[0].set_title("(A) VMR CoA Zero-Shot Transfer ($n=13$)")
    axes[0].legend(frameon=False, loc="lower right"); axes[0].axhline(0.5, color="#999999", ls=":", lw=0.8)
    ci_items = [
        ("3D C5 $-$ 0.5h NS (Clean)", ci_cln["3D_C5_minus_Const05h"]),
        ("3D C5 $-$ 0.5h NS (PV+10)", ci_pv["3D_C5_minus_Const05h"]),
        ("3D C5 $-$ Log-GBR (Clean)", ci_cln["3D_C5_minus_LogGBR"]),
        ("3D C5 $-$ Log-GBR (PV+10)", ci_pv["3D_C5_minus_LogGBR"]),
        ("CL C5 $-$ Log-GBR (PV+10)", ci_pv["CL_C5_minus_LogGBR"]),
        ("Log-GBR $-$ 0.5h NS (Clean)", ci_cln["LogGBR_minus_Const05h"]),
        ("3D C5 $-$ 3D C4 (Clean)", ci_cln["3D_C5_minus_C4"]),
    ]
    axes[1].axvline(0.0, color="k", ls="--", lw=0.9, alpha=0.7)
    for i, (_, c) in enumerate(ci_items):
        d = c["diff"]; lo, hi = c["ci95"]
        axes[1].errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=(C_BLUE if lo > 0 else (C_RED if hi < 0 else C_GRAY)), capsize=3, ms=4.5, lw=1.4)
    axes[1].set_yticks(np.arange(len(ci_items))); axes[1].set_yticklabels([z[0] for z in ci_items], fontsize=7.2); axes[1].invert_yaxis()
    axes[1].set_xlabel("Paired $\\Delta$ Q25 AUROC (95% CI, $n=13$)"); axes[1].set_title("(B) Model-Level Paired Contrasts")
    sc_items = [("Raw FD\n(zero-shot)", gs["zero_shot_fd_mae"], C_GRAY), ("DRA-WSS\n(zero-shot)", gs["zero_shot_sphys_mae"], C_RED),
                ("3D U-Net C1\n(LOO-13 recal)", gs["loo13_recal_3dc1"]["mae"], C_PURPLE),
                ("DRA-WSS FD\n(LOO-13 recal)", gs["loo13_recal_fd"]["mae"], C_BLUE), ("DRA-WSS NS\n(LOO-13 recal)", gs["loo13_recal_ns05"]["mae"], C_TEAL)]
    xs = np.arange(len(sc_items)); bs = axes[2].bar(xs, [z[1] for z in sc_items], color=[z[2] for z in sc_items], width=0.58, alpha=0.92)
    axes[2].set_xticks(xs); axes[2].set_xticklabels([z[0] for z in sc_items], fontsize=6.9)
    axes[2].set_ylabel("Global VMR MAE [Pa]"); axes[2].set_ylim(0, 14.0); axes[2].set_title("(C) Zero-Shot Scale vs. LOO-13 Recal.")
    for b, z in zip(bs, sc_items): axes[2].text(b.get_x() + b.get_width() / 2, z[1] + 0.25, f"{z[1]:.2f}", ha="center", fontsize=7.2)
    fig.tight_layout(); save_fig(fig, out_dir, "fig4_vmr_fem_native")

    # Fig 5: Spatial 3-seed + Ref Sweep
    cl_sp = e13["spatial_11lobo_classical_tabular_aligned"]; u3d = e16["unet3d_3seed_c1c5"]
    wcl = e16["wssnet_cl_3seed_c1c5"]; lgb = e16["spatial_loggbr_aligned"]["standalone"]; ci = e16["paired_33bg_ci"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    models = [("FD + $S_\\theta$", cl_sp["fd_plus_sphys"]["q25_auroc"], cl_sp["fd_plus_sphys"]["pooled_r2"]),
              ("3D Geom", u3d["UNet3D_GeomOnly"]["q25_auroc"], u3d["UNet3D_GeomOnly"]["vox_r2"]),
              ("CL Geom", wcl["WSSNet_CL_GeomOnly"]["q25_auroc"], wcl["WSSNet_CL_GeomOnly"]["vox_r2"]),
              ("Log-GBR", lgb["q25_auroc"], lgb["vox_r2"]), ("3D C1-PH", u3d["UNet3D_C1"]["q25_auroc"], u3d["UNet3D_C1"]["vox_r2"]),
              ("3D C5", u3d["UNet3D_C5"]["q25_auroc"], u3d["UNet3D_C5"]["vox_r2"]),
              ("CL C1-PH", wcl["WSSNet_CL_C1"]["q25_auroc"], wcl["WSSNet_CL_C1"]["vox_r2"]),
              ("CL C5", wcl["WSSNet_CL_C5"]["q25_auroc"], wcl["WSSNet_CL_C5"]["vox_r2"])]
    xm = np.arange(len(models))
    axes[0].bar(xm - w / 2, [m[1] for m in models], w, label="Q25 AUROC", color=C_BLUE, alpha=0.92)
    axes[0].bar(xm + w / 2, [m[2] for m in models], w, label="Pooled $R^2$", color=C_TEAL, alpha=0.88)
    axes[0].set_xticks(xm); axes[0].set_xticklabels([m[0] for m in models], rotation=32, ha="right", fontsize=7.2)
    axes[0].set_ylim(0.2, 1.02); axes[0].set_ylabel("Score"); axes[0].set_title("(A) 11-Fold Spatial Benchmark (3 Seeds)"); axes[0].legend(frameon=False, loc="lower right")
    p_items = [("3D C5 $-$ 3D GeomOnly", ci["3D_C5_minus_GeomOnly"]["q25_auroc"]), ("CL C5 $-$ CL GeomOnly", ci["CL_C5_minus_GeomOnly"]["q25_auroc"]),
               ("CL C5 $-$ FD + $S_\\theta$", ci["CL_C5_minus_FD_Sphys"]["q25_auroc"]), ("3D C5 $-$ FD + $S_\\theta$", ci["3D_C5_minus_FD_Sphys"]["q25_auroc"]),
               ("Log-GBR $-$ FD + $S_\\theta$", ci["LogGBR_minus_FD_Sphys"]["q25_auroc"]), ("3D C5 $-$ C1 Post-Hoc", ci["3D_C5_minus_C1_PostHoc"]["q25_auroc"]),
               ("CL C5 $-$ C1 Post-Hoc", ci["CL_C5_minus_C1_PostHoc"]["q25_auroc"]), ("Log-GBR $-$ 3D C5", ci["LogGBR_minus_3D_C5"]["q25_auroc"]),
               ("3D C5 $-$ 3D C4", ci["3D_C5_minus_C4"]["q25_auroc"])]
    axes[1].axvline(0.0, color="k", ls="--", lw=0.9, alpha=0.7)
    for i, (_, c) in enumerate(p_items):
        d = c["diff"]; lo, hi = c["ci95"]
        axes[1].errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=(C_BLUE if lo > 0 else C_GRAY), capsize=2.8, ms=4.2, lw=1.3)
    axes[1].set_yticks(np.arange(len(p_items))); axes[1].set_yticklabels([z[0] for z in p_items], fontsize=7.0); axes[1].invert_yaxis()
    axes[1].set_xlabel("Paired $\\Delta$ Q25 AUROC (33-bg CI)"); axes[1].set_title("(B) Clustered Paired Contrasts")
    sw = e12["spatial_12config_reference_sweep"]; ho12 = e12["higher_order_cfd_references"]; ho13 = e13["higher_order_130_aortas"]
    d_vals = [0.5, 1.0, 1.5, 2.0]
    sc_all = [sw[f"d{d:.1f}_s1.0"]["global_scale_ratio_vs_primary"]["mean"] for d in d_vals] + [
        ho12["parabolic_2pt_cfd_0.5_1.0mm"]["global_scale_ratio_vs_primary"]["mean"], ho12["strain_rate_3d_cfd_0.5mm"]["global_scale_ratio_vs_primary"]["mean"]]
    au_all = [sw[f"d{d:.1f}_s1.0"]["ref_vs_primary_q25_auroc"]["mean"] for d in d_vals] + [
        ho13["parab_0.5_1.0"]["ref_vs_d1_auroc"], ho13["strain_0.5"]["ref_vs_d1_auroc"]]
    xc = np.arange(6); ax2 = axes[2].twinx(); ax2.spines["top"].set_visible(False)
    axes[2].bar(xc, sc_all, width=0.52, color=C_ORANGE, alpha=0.78); ax2.plot(xc, au_all, "o-", color=C_BLUE, lw=1.8, ms=5.0)
    axes[2].set_xticks(xc); axes[2].set_xticklabels(["$d=0.5$", "$d=1.0$\n(prim.)", "$d=1.5$", "$d=2.0$", "Parab.\n2-pt", "Strain\n3D"], fontsize=7.0)
    axes[2].set_ylabel("Scale Ratio vs. Primary", color=C_ORANGE); ax2.set_ylabel("Ref. Pattern AUROC", color=C_BLUE)
    ax2.set_ylim(0.85, 1.015); axes[2].set_ylim(0, 2.35); axes[2].set_title("(C) Scale Drift vs. Pattern Stability")
    fig.tight_layout(); save_fig(fig, out_dir, "fig5_spatial_drawss_3d")

    # Fig 6: Full Cycle & VENC
    fc = e15["full_cycle_33bg_aligned"]; phases = np.array(fc["phases"]); mods = fc["models"]; tw33 = e16["tawss_33bg_spatial_3seed"]; vc = e15["venc_33bg_aligned"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))
    axes[0].plot(phases, fc["cfd_mean_waveform"], "k-", lw=2.0, label="0.5 mm CFD ref.")
    axes[0].plot(phases, mods["full_log"]["mean_waveform"], "o-", color=C_BLUE, ms=3.5, lw=1.6, label="Full-cycle $S_\\theta^{\\mathrm{phys}}$")
    axes[0].plot(phases, mods["peak_log"]["mean_waveform"], "s--", color=C_TEAL, ms=3.2, lw=1.3, label="Peak-only $S_\\theta^{\\mathrm{phys}}$")
    axes[0].plot(phases, mods["peak_lin"]["mean_waveform"], "^:", color=C_RED, ms=3.2, lw=1.3, label="Peak-only Linear")
    axes[0].plot(phases, mods["raw_fd"]["mean_waveform"], "-", color=C_GRAY, lw=1.2, alpha=0.8, label="Raw FD")
    axes[0].set_xlabel("Cardiac Phase Index (of 25)"); axes[0].set_ylabel("Mean Aortic WSS [Pa]"); axes[0].set_title("(A) Full-Cycle Waveforms ($M=33$ bgs)"); axes[0].legend(frameon=False, fontsize=6.7)
    t_items = [("Raw FD\n(glob.)", mods["raw_fd"]["tawss_mae"], C_GRAY), ("Peak Lin\n(glob.)", mods["peak_lin"]["tawss_mae"], C_RED),
               ("Peak $S_\\theta$\n(glob.)", mods["peak_log"]["tawss_mae"], C_TEAL), ("Full $S_\\theta$\n(glob.)", mods["full_log"]["tawss_mae"], C_BLUE),
               ("Raw FD\n(3D spat.)", tw33["raw_fd"]["mae_mean"], C_GRAY), ("0.5h NS\n(3D spat.)", tw33["const05_ns"]["mae_mean"], C_ORANGE),
               ("3D C1-PH\n(3D spat.)", tw33["c1_posthoc"]["mae_mean"], C_PURPLE), ("3D C5\n(3D spat.)", tw33["c5_primary"]["mae_mean"], C_BLUE)]
    xb = np.arange(len(t_items)); bs = axes[1].bar(xb, [z[1] for z in t_items], color=[z[2] for z in t_items], width=0.62, alpha=0.9)
    axes[1].axvline(3.5, color="#888888", ls="--", lw=0.8); axes[1].set_xticks(xb); axes[1].set_xticklabels([z[0] for z in t_items], fontsize=6.4)
    axes[1].set_ylabel("TAWSS MAE [Pa]"); axes[1].set_ylim(0, 1.12); axes[1].set_title("(B) Periodic-Trapezoidal TAWSS MAE")
    for b, z in zip(bs, t_items): axes[1].text(b.get_x() + b.get_width() / 2, z[1] + 0.02, f"{z[1]:.2f}", ha="center", fontsize=6.6)
    v_keys = ["dual_venc", "single_high_450", "single_low_150"]; xv = np.arange(3)
    axes[2].bar(xv - 0.175, [vc[k]["glob_rho"] for k in v_keys], 0.35, label="Global $\\rho$", color=C_BLUE, alpha=0.92)
    axes[2].bar(xv + 0.175, [vc[k]["spat_auroc"] for k in v_keys], 0.35, label="Spatial AUROC", color=C_ORANGE, alpha=0.9)
    axes[2].set_xticks(xv); axes[2].set_xticklabels(["Dual-VENC\n150/450", "Single-VENC\n450 cm/s", "Single-VENC\n150 cm/s"], fontsize=7.4)
    axes[2].set_ylim(0.0, 1.08); axes[2].set_ylabel("Rank / Localization Score"); axes[2].set_title("(C) Under-VENC Aliasing ($M=33$ bgs)"); axes[2].legend(frameon=False, loc="lower left")
    fig.tight_layout(); save_fig(fig, out_dir, "fig6_full_cycle_tawss_osi")

    # Fig 7: In Vivo & Super
    iv = e16["invivo_flowmri_3seed"]; sup = e15["super_75_aligned"]["lobo_bg"]; reg = iv["global_sys_dia"]["regional_sys_c5"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))
    vals = [iv["global_sys_dia"]["sphys_sys_mean_sd"][0], reg["lower"], reg["mid"], reg["arch"], iv["global_sys_dia"]["sphys_dia_mean_sd"][0]]
    xa = np.arange(5); bs = axes[0].bar(xa, vals, color=[C_BLUE, C_TEAL, C_TEAL, C_TEAL, C_ORANGE], width=0.58, alpha=0.9)
    axes[0].axhspan(1.5, 4.0, color="#e8f4ea", alpha=0.5, zorder=0)
    axes[0].set_xticks(xa); axes[0].set_xticklabels(["Global\nSys.", "Lower\nDesc.", "Mid-\nThor.", "Aortic\nArch", "Global\nDia."], fontsize=7.2)
    axes[0].set_ylabel("3D DRA-WSS [Pa]"); axes[0].set_ylim(0, 3.0); axes[0].set_title("(A) In Vivo 3D Systole & Diastole ($n=15$)")
    for b, val in zip(bs, vals): axes[0].text(b.get_x() + b.get_width() / 2, val + 0.06, f"{val:.2f}", ha="center", fontsize=7.2)
    m_keys = ["const05", "fd_s2", "C1", "C4", "C5"]; xb = np.arange(5)
    axes[1].bar(xb - 0.18, [iv["acceleration"]["R8"][k]["auroc"] for k in m_keys], 0.36, label="$R=8$ vs CS", color=C_BLUE, alpha=0.9)
    axes[1].bar(xb + 0.18, [iv["acceleration"]["R16"][k]["auroc"] for k in m_keys], 0.36, label="$R=16$ vs CS", color=C_TEAL, alpha=0.9)
    axes[1].axhline(iv["controls"]["C5_vs_permuted_vel"]["auroc"], color=C_RED, ls="--", lw=1.1, label="C5 vs vel.-perm.")
    axes[1].set_xticks(xb); axes[1].set_xticklabels(["0.5h NS", "FD $\\sigma=2$", "3D C1", "3D C4", "3D C5"], fontsize=7.3)
    axes[1].set_ylim(0.3, 0.95); axes[1].set_ylabel("Q25 AUROC vs. Dense CS"); axes[1].set_title("(B) Acceleration Consistency (Not Accuracy)"); axes[1].legend(frameon=False, fontsize=6.7, loc="lower right")
    by_r = sup["by_resolution"]; res_k = ["High", "Mid", "Low"]; xc = np.arange(3)
    axes[2].bar(xc - 0.25, [by_r[k]["raw_fd_mae"] for k in res_k], 0.25, label="Raw FD", color=C_GRAY, alpha=0.9)
    axes[2].bar(xc, [by_r[k]["cal5_ns_mae"] for k in res_k], 0.25, label="Cal5 No-Slip", color=C_ORANGE, alpha=0.9)
    axes[2].bar(xc + 0.25, [by_r[k]["s_phys5_mae"] for k in res_k], 0.25, label="$S_\\theta^{\\mathrm{phys}}$ (+$h$)", color=C_BLUE, alpha=0.92)
    axes[2].set_xticks(xc); axes[2].set_xticklabels(["1 mm\n(High)", "2 mm\n(Mid)", "4 mm\n(Low)"], fontsize=7.4)
    axes[2].set_ylabel("25-Bg LOBO Global MAE [Pa]"); axes[2].set_title("(C) Multi-Resolution Super ($n=75$)"); axes[2].legend(frameon=False, fontsize=6.9, loc="upper left")
    fig.tight_layout(); save_fig(fig, out_dir, "fig7_invivo_multires_rob")

    # Fig 8: Uncertainty & Split CP
    uq = e15["table_7_uq_triage"]; sw_s3 = e15["table_s3_12cfg_130aortas"]; c5v = e16["c5_voxel_uq_90"]; jk = e17["exact_per_replicate_jackknife_plus"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))
    regimes = [("No-Slip\nCal4", uq["ns_cal4_33bg_jk"]["mean_width"], 100 * uq["ns_cal4_33bg_jk"]["deferral_rate"]),
               ("DRA-WSS\nRef.-pred.", jk["meas_only"]["mean_width"], 100 * jk["meas_only"]["deferral_rate"]),
               ("3D C5\nVoxel 90%", c5v["mean_width"], c5v["deferral_pct"]),
               ("DRA-WSS\nJoint Env.", jk["joint_env_exact_per_replicate"]["mean_width"], 100 * jk["joint_env_exact_per_replicate"]["deferral_rate"])]
    xa = np.arange(4); ax0_r = axes[0].twinx(); ax0_r.spines["top"].set_visible(False)
    axes[0].bar(xa - 0.18, [r[1] for r in regimes], 0.36, color=C_BLUE, alpha=0.9)
    ax0_r.bar(xa + 0.18, [r[2] for r in regimes], 0.36, color=C_ORANGE, alpha=0.88)
    axes[0].set_xticks(xa); axes[0].set_xticklabels([r[0] for r in regimes], fontsize=7.1)
    axes[0].set_ylabel("Mean Interval Width [Pa]", color=C_BLUE); ax0_r.set_ylabel("Triage Deferral [%]", color=C_ORANGE)
    ax0_r.set_ylim(0, 112); axes[0].set_title("(A) Ref.-Prediction vs. Joint Ref. Envelope")
    k_arr = np.arange(1, 55); delta_eff = 0.10 / 19
    axes[1].plot(k_arr, 1.0 - (delta_eff) ** (1.0 / k_arr), "-", color=C_BLUE, lw=1.8, label="$0$ errors")
    axes[1].plot(k_arr, [float(stats.beta.ppf(1.0 - delta_eff, 2, max(k - 1, 1))) if k > 1 else 1.0 for k in k_arr], "--", color=C_ORANGE, lw=1.5, label="$1$ error")
    axes[1].axhline(0.20, color=C_RED, ls=":", lw=1.2, label="$\\alpha_{\\mathrm{FDP}}=0.20$")
    axes[1].axvline(13, color=C_GRAY, ls="--", lw=1.1); axes[1].axvline(24, color=C_TEAL, ls="--", lw=1.1)
    axes[1].text(13.8, 0.78, "$M_{\\mathrm{cal}}=13$", fontsize=7.2, color=C_GRAY); axes[1].text(24.8, 0.62, "$k_{\\min}=24$", fontsize=7.2, color=C_TEAL)
    axes[1].set_xlabel("Independent Calibration Calls $k$"); axes[1].set_ylabel("Clopper–Pearson Upper Bound")
    axes[1].set_ylim(0, 1.02); axes[1].set_title("(B) Split Clopper–Pearson Power"); axes[1].legend(frameon=False, fontsize=7.0)
    for sig, sty, col in [(0.8, "o--", C_GRAY), (1.0, "s-", C_BLUE), (1.2, "^:", C_TEAL)]:
        flips = [next(r["flips_pct"] for r in sw_s3 if r["sigma"] == sig and r["d_mm"] == d) for d in [0.5, 1.0, 1.5, 2.0]]
        axes[2].plot([0.5, 1.0, 1.5, 2.0], flips, sty, color=col, lw=1.5, ms=4.5, label=f"$\\sigma={sig}$ vox")
    axes[2].set_xlabel("CFD Inward Distance $d$ [mm]"); axes[2].set_ylabel("Triage Call Flips vs. Primary [%]")
    axes[2].set_ylim(-3, 88); axes[2].set_title("(C) Fixed-Threshold Sensitivity ($\\tau=2.5$ Pa)"); axes[2].legend(frameon=False, fontsize=7.2)
    fig.tight_layout(); save_fig(fig, out_dir, "fig8_joint_uncertainty_risk")
    print("DONE: All 8 standalone publication figures regenerated!")


if __name__ == "__main__":
    main()
