"""Configurable data, results, and figure paths via environment variables.

Default paths are relative to the repository root so no machine-specific paths are hardcoded.
Override any location with environment variables:
  DRAWSS_DATA_ROOT       (default: <repo>/data)
  DRAWSS_RACLETTE_BASE   (default: <data>/raclette/7p_2Venc)
  DRAWSS_RACLETTE_SUPER  (default: <data>/raclette/7p_2Venc_Super)
  DRAWSS_VMR_NPZ         (default: <data>/vmr/vmr_2mm_volumes.npz)
  DRAWSS_FLOWMRI_ROOT    (default: <data>/flowmri_net)
  DRAWSS_RESULTS_DIR     (default: <repo>/results)
  DRAWSS_FIGURES_DIR     (default: <repo>/paper/figures_final)
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("DRAWSS_DATA_ROOT", REPO_ROOT / "data"))

RACLETTE_BASE = Path(os.environ.get("DRAWSS_RACLETTE_BASE", DATA_ROOT / "raclette" / "7p_2Venc"))
RACLETTE_SUPER = Path(os.environ.get("DRAWSS_RACLETTE_SUPER", DATA_ROOT / "raclette" / "7p_2Venc_Super"))
VMR_NPZ = Path(os.environ.get("DRAWSS_VMR_NPZ", DATA_ROOT / "vmr" / "vmr_2mm_volumes.npz"))
FLOWMRI_ROOT = Path(os.environ.get("DRAWSS_FLOWMRI_ROOT", DATA_ROOT / "flowmri_net"))

RESULTS_DIR = Path(os.environ.get("DRAWSS_RESULTS_DIR", REPO_ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("DRAWSS_FIGURES_DIR", REPO_ROOT / "paper" / "figures_final"))
