# Dataset Acquisition and Third-Party Redistribution Rights

**No third-party raw imaging, CFD, or finite-element datasets are redistributed in this repository or in the GitHub/Zenodo release archives.** Users must obtain each public dataset directly from its original repository under its respective license and data-use agreement.

---

## 1. RACLETTE Synthetic Dual-VENC 4D Flow MRI
- **Reference:** Dirix et al. (2025), *RACLETTE: Synthetic 4D Flow MRI Dataset for Aortic Hemodynamics*.
- **Subsets used:**
  - `7p_2Venc` (130 peak-systolic geometries across 33 anatomical backgrounds + 13-phase cardiac cycle volumes)
  - `7p_2Venc_Super` (25 anatomically distinct backgrounds at 1, 2, and 4 mm isotropic spacing)
- **Expected local layout:**
  ```text
  $DRAWSS_DATA_ROOT/raclette/7p_2Venc/VirtualSubject_n*/{Data,GroundTruth}/...
  $DRAWSS_DATA_ROOT/raclette/7p_2Venc_Super/VirtualSubject_n*/{Data/{High,Mid,Low},GroundTruth,meta_high.json}
  ```
- **Redistribution note:** Original `.pv` volumes are not redistributed here; `pyvista_zstd` is required only if re-extracting raw `.pv` files from scratch.

## 2. Vascular Model Repository (VMR) — Aortic Coarctation 3D FSI Models
- **Reference:** Wilson et al. (2013), *The Vascular Model Repository* (<https://www.vascularmodel.com>); coarctation FSI collection (`0227_H_AO_COA_3D_FSI_REST` through `0240_H_AO_COA_3D_FSI_REST`, excluding `0232`; Nair, Pfaller, Dual, McElhinney, Ennis, and Marsden).
- **Expected local layout:** Rasterized 2.0 mm box-averaged volumes and post-processed P1 FEM wall traction saved to `$DRAWSS_VMR_NPZ` (`data/vmr/vmr_2mm_volumes.npz`).
- **Redistribution note:** Original `.vtu` meshes and rasterized `.npz` volumes are not redistributed here. Patient-level de-identification linkage is not bundled in the public `.vtu` headers; statistical inference is therefore performed at the model level ($n=13$).

## 3. FlowMRI-Net Prospective *In Vivo* Aortic 4D Flow MRI
- **Reference:** Jacobs et al. (2025), *FlowMRI-Net: Physics-Guided Deep Learning Reconstruction for Accelerated 4D Flow MRI*.
- **Cohort used:** All 15 prospective healthy volunteers (`philips_aorta/vol01`–`vol15`, 1.5 T Philips, 2.5 mm isotropic, dense compressed-sensing reference and $R=8/16$ accelerated reconstructions).
- **Expected local layout:**
  ```text
  $DRAWSS_DATA_ROOT/flowmri_net/philips_aorta/vol*/{gt_imdata.npy,segmentation_full.npy}
  $DRAWSS_DATA_ROOT/flowmri_net/cache/vol*_{R8,R16}_flowmri_net.npy
  ```
- **Ethics & redistribution note:** Acquired under institutional ethics approval with written informed consent as reported in Jacobs et al. (2025). No human MRI data are redistributed in this archive.
