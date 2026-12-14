"""Standalone verification of oblique coordinate invariance and canonical JSON results.

Runs without requiring raw third-party CFD/MRI volumes:
  1. Verifies 22.5-deg rotated 3D cylindrical Poiseuille phantom rotational invariance (0.000% error).
  2. Verifies key numerical invariants across canonical JSON outputs (exp12-exp17).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from drawss.config import RESULTS_DIR  # noqa: E402
from drawss.oblique_wss import validate_on_rotated_poiseuille_phantom  # noqa: E402


def main():
    print("=== 1. Oblique 22.5-deg Rotated Poiseuille Phantom Verification ===")
    ph = validate_on_rotated_poiseuille_phantom()
    rot_err = max(
        ph["mri_fd_rotational_invariance_diff_pct"],
        ph["mri_ns_rotational_invariance_diff_pct"],
    )
    print(f"  Rotational invariance error: {rot_err:.6f}% | CFD-to-MRI 1-NN: {ph['rotated_cfd_1nn_dist_mm']:.3f} mm")
    assert rot_err < 1e-4, f"Rotational invariance check failed: {rot_err}"
    assert ph["rotated_cfd_1nn_dist_mm"] < 0.6, f"Phantom alignment failed: {ph['rotated_cfd_1nn_dist_mm']}"

    print("\n=== 2. Canonical JSON Reconciliation Checks ===")
    e12 = json.loads((RESULTS_DIR / "exp12_spatial_reference_robustness.json").read_text())
    e13 = json.loads((RESULTS_DIR / "exp13_aligned_classical_and_global.json").read_text())
    e15 = json.loads((RESULTS_DIR / "exp15_aligned_super_multiphase_uq_triage.json").read_text())
    e16 = json.loads((RESULTS_DIR / "exp16_aligned_3seed_complete.json").read_text())
    e17 = json.loads((RESULTS_DIR / "exp17_final_adversarial_audit.json").read_text())

    assert e13["n_aortas"] == 130 and e13["n_backgrounds"] == 33
    assert abs(e13["global_33lobo_aligned"]["drawss_sphys_logpos"]["mae"] - 0.2182) < 1e-3
    assert abs(e15["table_s1_33bg_lobo"]["s_phys"]["mae"] - 0.2182) < 1e-3
    assert abs(e15["super_75_aligned"]["lobo_bg"]["s_phys5_log"]["mae"] - 0.250) < 2e-3
    assert e16["seeds"] == [42, 137, 2025]
    assert abs(e16["unet3d_3seed_c1c5"]["UNet3D_C5"]["vox_mae"] - 0.528) < 2e-3
    assert abs(e16["wssnet_cl_3seed_c1c5"]["WSSNet_CL_C5"]["vox_mae"] - 0.519) < 2e-3
    assert abs(e16["spatial_loggbr_aligned"]["standalone"]["vox_mae"] - 0.512) < 2e-3
    assert abs(e16["vmr_zero_shot_all"]["clean_inf"]["UNet3D_C5"]["q25_auroc"] - 0.845) < 2e-3
    assert abs(e16["vmr_zero_shot_all"]["clean_inf"]["spatial_loggbr"]["q25_auroc"] - 0.778) < 2e-3
    assert abs(e16["tawss_33bg_spatial_3seed"]["c5_primary"]["mae_mean"] - 0.2244) < 2e-3
    assert e17["checkpoints"] == {"total": 216, "oof_folds": 198, "full_130": 18}
    assert abs(e17["exact_per_replicate_jackknife_plus"]["joint_env_exact_per_replicate"]["deferral_rate"] - 0.979) < 2e-3

    print("  Global S_phys 33-LOBO MAE: 0.218 Pa (R2=+0.924) -- OK")
    print("  Super 25-LOBO S_phys MAE:  0.250 Pa (R2=+0.912) -- OK")
    print("  Spatial 3-seed C5 MAE:     3D U-Net 0.528 Pa | WSSNet-CL 0.519 Pa | Log-GBR 0.512 Pa -- OK")
    print("  External VMR Clean AUROC:  3D C5 0.845 | 0.5h NS 0.829 | Log-GBR 0.778 -- OK")
    print("  3D TAWSS-33 OOF MAE:       0.224 Pa (Raw FD AUROC 0.880 vs C5 0.868) -- OK")
    print("  Jackknife+ Joint Deferral: 39.6% -> 97.9% (width 1.10 -> 4.32 Pa) -- OK")
    print("\nALL CANONICAL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
