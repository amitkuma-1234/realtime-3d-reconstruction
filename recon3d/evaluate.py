"""Evaluation helpers: dense depth metrics and mesh accuracy / completeness.

Mesh metrics follow the usual 3D-reconstruction protocol (e.g. Knapitsch et al.,
"Tanks and Temples"): sample points on both surfaces, then
  accuracy     = distance from reconstructed points to the reference surface
  completeness = distance from reference points to the reconstruction
  precision / recall = fraction of those distances below a threshold, F-score = harmonic mean."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def depth_metrics(pred: np.ndarray, gt: np.ndarray, min_depth: float = 0.1, max_depth: float = 5.0) -> dict | None:
    """Standard monocular-depth metrics on pixels where both maps are valid."""
    m = (gt > min_depth) & (gt < max_depth) & (pred > 0) & np.isfinite(pred)
    if m.sum() < 100:
        return None
    p, g = pred[m].astype(np.float64), gt[m].astype(np.float64)
    ratio = np.maximum(p / g, g / p)
    return {
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "n": int(m.sum()),
    }


def fit_depth_to_gt(disp: np.ndarray, gt: np.ndarray, min_depth: float = 0.1, max_depth: float = 5.0) -> np.ndarray:
    """Oracle: least-squares scale & shift of disparity against ground-truth inverse depth.
    Measures the network alone, independent of how well SLAM can align it."""
    m = (gt > min_depth) & (gt < max_depth) & (disp > 0)
    A = np.c_[disp[m], np.ones(m.sum())]
    s, b = np.linalg.lstsq(A, 1.0 / gt[m], rcond=None)[0]
    inv = s * disp + b
    out = np.zeros_like(disp, dtype=np.float32)
    ok = inv > 1e-6
    out[ok] = 1.0 / inv[ok]
    return out


def sample_surface(mesh, n: int = 200_000, seed: int = 0) -> np.ndarray:
    """Uniform random points on an Open3D triangle mesh (area-weighted)."""
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    if len(F) == 0:
        return np.zeros((0, 3))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]


def mesh_metrics(pred_pts: np.ndarray, ref_pts: np.ndarray, threshold: float = 0.05) -> dict:
    d_pr = cKDTree(ref_pts).query(pred_pts, workers=-1)[0]  # accuracy
    d_rp = cKDTree(pred_pts).query(ref_pts, workers=-1)[0]  # completeness
    precision = float(np.mean(d_pr < threshold))
    recall = float(np.mean(d_rp < threshold))
    return {
        "accuracy_median": float(np.median(d_pr)),
        "completeness_median": float(np.median(d_rp)),
        "precision": precision,
        "recall": recall,
        "fscore": 2 * precision * recall / max(precision + recall, 1e-12),
        "threshold": threshold,
    }


def sim3_pose(T_cw: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Express a pose estimated in the SLAM frame in a target frame, given the Sim(3)
    X_target = s R X_slam + t. Depths in the target frame are s times the SLAM depths."""
    out = np.eye(4)
    out[:3, :3] = T_cw[:3, :3] @ R.T
    out[:3, 3] = -out[:3, :3] @ t + s * T_cw[:3, 3]
    return out
