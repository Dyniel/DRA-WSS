# DRA-WSS: Distinct Recoverability of Spatial Wall Shear Stress Patterns and Physical Scale in 4D Flow MRI

Reproducibility repository for the manuscript:

> **Distinct Recoverability of Spatial Wall Shear Stress Patterns and Physical Scale in 4D Flow MRI**
> Daniel Cieślak and Andrzej Czyżewski

---

## Overview

Estimating aortic wall shear stress (WSS) from clinical 4D Flow MRI (2.0–2.5 mm isotropic spacing) is constrained by partial-volume averaging across a sub-millimeter viscous boundary layer. **Decomposed Reference-Aware WSS (DRA-WSS)** exploits the distinct recoverability of relative spatial shear patterns versus absolute physical scale by factorizing 3D scalar wall shear stress as

$$\hat{\tau}_{\mathrm{DRA}}(\mathbf{x}, t) = S_\theta^{\mathrm{phys}}(t) \cdot M_\psi(\mathbf{x}, t)$$

where:
- **$S_\theta^{\mathrm{phys}}(t) > 0$** is a positive log-link global physical scale head calibrated from world-frame finite-difference shear, blood volume fraction $\phi_b$, flux weight $w_{\mathrm{flux}}$, and voxel spacing $h$. It prevents negative diastolic extrapolation and admits two-parameter recalibration under external acquisition shifts.
- **$M_\psi(\mathbf{x}, t)$** is a unit-mean spatial pattern estimator ($\overline{M_\psi} \equiv 1$ over the lumen wall $\partial\Omega$), implemented with backbone-agnostic 3D U-Net (`WSSNet3D`) or centerline-orthogonal 2D U-Net (`WSSNet-CL`) models trained on unit-mean normalized targets.
- **Reference-aware uncertainty quantification** combines anatomy-level Hierarchical Jackknife+ prediction intervals ($M=33$ independent backgrounds) with the aggregate 0.5 mm CFD operator scale envelope ($s \in [0.520, 1.579]$ across 12 admissible reference constructions).

---

## Key Results

All headline numbers below are stored in `results/` and verified by `scripts/verify_canonical_results.py`.

| Benchmark / Regime | Estimator | Key Metrics |
| :--- | :--- | :--- |
| **RACLETTE Base Global** ($n=130$, 33-bg LOBO) | Raw FD → DRA-WSS $S_\theta^{\mathrm{phys}}$ | MAE: `2.304` → **`0.218 Pa`** ($R^2 = +0.924$, $\rho = 0.961$) |
| **RACLETTE Super Multi-Res** ($n=75$, 1–4 mm, 25-bg LOBO) | Raw FD → $S_\theta^{\mathrm{phys}}(+h)$ | MAE: `2.126` → **`0.250 Pa`** ($R^2 = +0.912$, $\rho = 0.942$) |
| **RACLETTE Spatial** ($n=130$, 11-fold × 3 seeds) | FD + $S_\theta^{\mathrm{phys}}$ / Log-GBR / 3D U-Net C5 / WSSNet-CL C5 | Voxel MAE: `0.767` / `0.512` / `0.528` / **`0.519 Pa`** · Q25 AUROC: `0.867` / `0.914` / `0.914` / **`0.919`** |
| **External VMR CoA Zero-Shot** ($n=13$ FEM models) | Const-0.5h NS / Log-GBR / 3D U-Net C5 / 3D U-Net C3 | Clean AUROC: `0.829` / `0.778` / `0.845` / **`0.850`** · PV+SNR10: `0.777` / `0.743` / `0.832` / **`0.840`** |
| **External VMR Global Scale** ($n=13$) | Zero-shot DRA-WSS → 2-param LOO-13 recal. | MAE: `8.95 Pa` → **`1.87 Pa`** (FD, $R^2 = +0.818$) / **`1.53 Pa`** (clean NS) |
| **3D Spatial TAWSS** (33 cycles, 429 OOF vols, periodic trap.) | Raw FD / 3D U-Net C5 | MAE: `0.945` → **`0.224 Pa`** · Q25 AUROC: **`0.880`** vs. `0.868` |
| **Prospective *In Vivo* FlowMRI-Net** ($n=15$, 2.5 mm) | 3D DRA-WSS C5 (no ground truth) | Systole `1.92 ± 0.38 Pa`, positive diastole `0.42 ± 0.09 Pa` (`0%` negative); vel.-perm. control $\rho=0.617$, AUROC `0.803` |
| **Reference Sweep & Triage** ($\tau = 2.5$ Pa, 12 configs) | Jackknife+ → Joint (+ ref. scale $s \in [0.520, 1.579]$) | Interval width: `1.10` → `4.32 Pa` · Deferral: `39.6%` → `97.9%` |

---

## Repository Structure

```text
DRA-WSS/
├── drawss/                              # Self-contained Python/PyTorch package
│   ├── config.py                        # Environment-configurable data/output paths
│   ├── oblique_wss.py                   # Oblique affine basis, world-XYZ normals & phantom test
│   ├── calibration.py                   # Standardized ridge & positive log-link scale head
│   ├── io_raclette.py                   # RACLETTE .pv loaders & dual-VENC decoder
│   ├── invivo.py                        # FlowMRI-Net 4-point velocity decoder & 3D operators
│   ├── models.py                        # Volumetric 3D U-Net (WSSNet3D) & WSSNet-CL (2D U-Net)
│   └── metrics.py                       # Per-aorta metrics & anatomy-clustered bootstrap CIs
├── scripts/
│   ├── verify_canonical_results.py      # Standalone phantom + canonical JSON verification
│   ├── reproduce_figures.py             # Regenerates standalone manuscript figures from JSONs
│   ├── run_exp12_reference_sweep.py     # 12-config spatial reference sweep + higher-order CFD
│   ├── run_exp13_rebuild_raclette.py    # Oblique-aligned 130-aorta volumes & global/classical table
│   ├── run_exp14a_wssnet_cl.py          # 11-fold x 3-seed WSSNet-CL + VMR zero-shot
│   ├── run_exp15_super_multiphase_uq.py # Super (n=75), 429-vol multiphase, Jackknife+, Split CP
│   └── run_exp16_3seed_c1c5_vmr_iv.py   # 3-seed C1-C5, VMR Log-GBR, 3D TAWSS, FlowMRI-Net
├── results/                             # Canonical oblique-aligned JSON outputs (exp12–exp17)
├── DATA_AVAILABILITY.md                 # Public dataset sources and redistribution policy
├── CITATION.cff                         # Citation metadata
├── LICENSE                              # Apache-2.0 (software)
├── LICENSE-DATA.md                      # CC BY 4.0 (original results and documentation)
├── pyproject.toml                       # Package metadata
└── requirements.txt                     # Pinned dependencies
```

---

## Installation

Tested with Python 3.12 on Linux:

```bash
git clone https://github.com/Dyniel/DRA-WSS.git
cd DRA-WSS
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

`pyvista_zstd` is required only when regenerating intermediate volumes directly from raw RACLETTE `.pv` files (see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)).

---

## Quick Verification & Figure Reproduction (No Raw Data Required)

Canonical JSON outputs are included in `results/` so the rotated 3D Poiseuille phantom test (`0.000000%` rotational invariance error), headline numerical checks, and standalone publication figures can be reproduced immediately:

```bash
# 1. Verify rotated 3D Poiseuille phantom & canonical JSON invariants
python scripts/verify_canonical_results.py

# 2. Regenerate standalone publication figures (Figs. 1, 3, 4, 5, 7, 8, 9, 10)
python scripts/reproduce_figures.py --out-dir ./reproduced_figures
```

---

## Full End-to-End Reproduction from Public Datasets

No third-party imaging, CFD, or finite-element datasets are redistributed in this repository. Follow [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) to obtain RACLETTE, VMR, and FlowMRI-Net under their respective terms, then point environment variables to your local data directory:

```bash
export DRAWSS_DATA_ROOT=/path/to/data
export DRAWSS_RACLETTE_BASE=$DRAWSS_DATA_ROOT/raclette/7p_2Venc
export DRAWSS_RACLETTE_SUPER=$DRAWSS_DATA_ROOT/raclette/7p_2Venc_Super
export DRAWSS_VMR_NPZ=$DRAWSS_DATA_ROOT/vmr/vmr_2mm_volumes.npz
export DRAWSS_FLOWMRI_ROOT=$DRAWSS_DATA_ROOT/flowmri_net
```

Run the pipeline in sequence:

```bash
python scripts/run_exp12_reference_sweep.py
python scripts/run_exp13_rebuild_raclette.py
python scripts/run_exp14a_wssnet_cl.py
python scripts/run_exp15_super_multiphase_uq.py
python scripts/run_exp16_3seed_c1c5_vmr_iv.py
python scripts/reproduce_figures.py
```

---

## Citation & Licensing

- **Citation:** See [CITATION.cff](CITATION.cff).
- **Software:** [Apache License 2.0](LICENSE).
- **Original benchmark results and documentation:** [CC BY 4.0](LICENSE-DATA.md). Third-party datasets are not redistributed and retain their upstream terms (see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)).
- **Archived results:** https://doi.org/10.5281/zenodo.25189873.
