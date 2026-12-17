"""
Created on Sat Nov 15 9:00:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Geometry utilities for 3D space curves.

"""

import numpy as np
from scipy.interpolate import UnivariateSpline
import torch


# --- Spline fitting & resampling ---

def fit_spline_1d(pts, k=3, s=None):
    """Fits a 1D smoothing spline to ``pts``."""
    t = np.linspace(0, 1, len(pts))
    s = len(pts) / s if s else len(pts) / 15
    return UnivariateSpline(t, pts, k=k, s=s)


def fit_spline_3d(pts, k=3, s=None):
    """Fits an independent 1D spline to each spatial coordinate of (N, 3)."""
    return tuple(fit_spline_1d(pts[:, i], k=k, s=s) for i in range(3))


def resample_curve_1d(pts, n_pts=None, s=None):
    """Smooths and resamples a 1D sequence via spline interpolation."""
    dt = max(n_pts or len(pts), 5)
    k = min(3, len(pts) - 1)
    if k == 0:
        return np.repeat(pts, dt, axis=0)
    return fit_spline_1d(pts, k=k, s=s)(np.linspace(0, 1, dt))


def resample_curve_3d(pts, n_pts=None, s=None):
    """Smooths and resamples an (N, 3) curve to float32 via spline fitting."""
    dt = max(n_pts or len(pts), 5)
    k = min(3, len(pts) - 1)
    if k == 0:
        return np.repeat(pts, dt, axis=0)
    t = np.linspace(0, 1, dt)
    splines = fit_spline_3d(pts, k=k, s=s)
    return np.column_stack([sp(t).astype(np.float32) for sp in splines])


# --- PCA via SVD ---

def pca_svd(pts, n_components=2):
    """
    Projects ``pts`` (N, D) onto its top ``n_components`` principal axes via
    SVD, returning ``(projected, explained_variance_ratio)``.
    """
    centered = np.asarray(pts, dtype=np.float64) - np.mean(pts, axis=0)
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    var = s**2
    ratio = var[:n_components] / max(float(var.sum()), 1e-12)
    return centered @ vh[:n_components].T, ratio


def curves_pca_projection(curve1, curve2):
    """Projects two 3D curves into their shared 2D PCA plane."""
    pts = np.vstack([curve1, curve2])
    center = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - center, full_matrices=False)
    basis = vh[:2].T
    return (curve1 - center) @ basis, (curve2 - center) @ basis


def curve_principal_direction(curve):
    """Returns the unit principal direction of an (N, 3) curve (z >= 0)."""
    centered = curve - curve.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    return -direction if direction[2] < 0 else direction


# --- Curve metrics & finite differences ---

def path_length(curve):
    """Computes total arc length of an (N, 3) curve."""
    return np.linalg.norm(curve[1:] - curve[:-1], axis=1).sum()


def max_l2_error(curve1, curve2):
    """Computes maximum pointwise L2 error between two equal-length curves."""
    assert curve1.shape == curve2.shape, "Curves have different number of pts"
    return np.linalg.norm(curve1 - curve2, axis=1).max()


def to_finite_diffs(xyz):
    """Translates a curve to the origin and computes leading-zero diffs."""
    out = np.array(xyz, copy=True)
    out -= out[0]
    out[-1:0:-1] -= out[-2::-1]
    return out


def reconstruct_diffs(diffs):
    """Reconstructs a 3D curve from a sequence of offset vectors."""
    if isinstance(diffs, torch.Tensor):
        start = torch.zeros(1, 3, device=diffs.device, dtype=diffs.dtype)
        return torch.cat([start, torch.cumsum(diffs, dim=0)], dim=0)
    start = np.zeros((1, 3))
    return np.concatenate([start, np.cumsum(diffs, axis=0)], axis=0)


def rmse(curve1, curve2):
    """Computes Root Mean Squared Error (RMSE) between two curves."""
    return np.sqrt(np.mean(np.sum((curve1 - curve2) ** 2, axis=1)))
