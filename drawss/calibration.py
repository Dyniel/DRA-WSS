"""Standardized ridge and positive log-link global scale calibration."""
from __future__ import annotations

import numpy as np


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 1.0):
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return mu, sd, w, float(y.mean())


def ridge_apply(model, X: np.ndarray) -> np.ndarray:
    mu, sd, w, b = model
    return ((X - mu) / sd) @ w + b


def log_ridge_fit_pred(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    lam: float = 1.0,
    eps: float = 1e-4,
) -> np.ndarray:
    model = ridge_fit(X_tr, np.log(np.maximum(y_tr, eps)), lam=lam)
    return np.exp(np.clip(ridge_apply(model, X_te), -10.0, 5.0))
