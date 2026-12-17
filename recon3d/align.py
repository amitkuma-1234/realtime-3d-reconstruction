"""Scale-and-shift alignment of relative AI depth to sparse SLAM depth.

Depth Anything predicts disparity d up to an affine ambiguity: 1/z = s * d + b.
For every keyframe, the SLAM map gives a few hundred pixels with known depth
(triangulated map points). We fit (s, b) robustly and convert the whole dense
prediction to depth in the SLAM frame, so all keyframes share one scale."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AlignResult:
    scale: float
    shift: float
    n_points: int
    n_inliers: int
    rel_error: float  # median |z_pred - z_sparse| / z_sparse on the inliers

    @property
    def ok(self) -> bool:
        return self.n_inliers >= 20 and self.scale > 0 and np.isfinite(self.rel_error)


def fit_scale_shift(disp: np.ndarray, z: np.ndarray, iters: int = 10, huber: float = 1.345,
                    ransac_trials: int = 100, seed: int = 0) -> AlignResult:
    """Robust fit of 1/z ~ s * disp + b.

    RANSAC on 2-point samples (in relative inverse-depth error) gives an outlier-free
    start; IRLS with Huber weights then refines (s, b) on all points."""
    disp = np.asarray(disp, np.float64)
    inv = 1.0 / np.asarray(z, np.float64)
    n = len(disp)
    if n < 3:
        return AlignResult(np.nan, np.nan, n, 0, np.inf)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(ransac_trials):
        i, j = rng.choice(n, 2, replace=False)
        if abs(disp[i] - disp[j]) < 1e-9:
            continue
        s = (inv[i] - inv[j]) / (disp[i] - disp[j])
        b = inv[i] - s * disp[i]
        if s <= 0:
            continue
        rel = np.abs(s * disp + b - inv) / inv
        cnt = int((rel < 0.1).sum())
        if best is None or cnt > best[0]:
            best = (cnt, s, b)
    if best is None:
        return AlignResult(np.nan, np.nan, n, 0, np.inf)
    _, s, b = best
    A = np.c_[disp, np.ones(n)]
    for _ in range(iters):
        r = (A @ [s, b] - inv) / inv  # relative residual
        sigma = 1.4826 * np.median(np.abs(r)) + 1e-9
        u = np.abs(r) / (huber * sigma)
        w = (1.0 / np.maximum(u, 1.0)) / inv ** 2  # Huber IRLS weight, relative-error scaling
        sw = np.sqrt(w)
        s, b = np.linalg.lstsq(A * sw[:, None], inv * sw, rcond=None)[0]
    pred = s * disp + b
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(1.0 / pred - z) / z
    inl = (pred > 0) & (rel < 0.15)
    return AlignResult(float(s), float(b), n, int(inl.sum()), float(np.median(rel[inl])) if inl.any() else np.inf)


def disparity_to_depth(disp: np.ndarray, a: AlignResult, max_depth: float) -> np.ndarray:
    """Dense depth from aligned disparity; invalid / too far pixels become 0."""
    inv = a.scale * disp + a.shift
    with np.errstate(divide="ignore"):
        z = np.where(inv > 1.0 / max_depth, 1.0 / inv, 0.0)
    return z.astype(np.float32)


def sample_at(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sampling of a single-channel image at sub-pixel coordinates
    (OpenCV convention: pixel centres at integer coordinates)."""
    h, w = img.shape
    x = np.clip(uv[:, 0], 0, w - 1.001)
    y = np.clip(uv[:, 1], 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
            + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])



def local_scale_field(depth: np.ndarray, uv: np.ndarray, z: np.ndarray, grid: tuple[int, int] = (4, 3),
                      smooth: float = 1.0, ridge: float = 0.1, clip: float = 0.3) -> np.ndarray | None:
    """Smooth per-pixel log-scale correction so that depth * exp(field) matches the sparse SLAM depth.

    A single scale/shift per image cannot fix low-frequency shape errors of the network (e.g. a
    floor that bends). The correction lives on a coarse gx x gy grid with bilinear interpolation,
    is fitted to log(z_slam / z_pred) with a smoothness term between neighbouring cells and a
    small ridge towards 0 (strong regularisation: sparse SLAM depth is noisy; on TUM fr1_xyz this
    beat a curvature penalty that leaves linear ramps unpenalised), and ignores outliers (3 MAD)."""
    h, w = depth.shape
    gx, gy = grid
    zp = sample_at(depth, uv)
    ok = (zp > 0) & (z > 0)
    if ok.sum() < 4 * gx * gy:
        return None
    r = np.clip(np.log(z[ok] / zp[ok]), -clip, clip)
    med = np.median(r)
    keep = np.abs(r - med) <= 3 * 1.4826 * np.median(np.abs(r - med)) + 1e-6
    u = uv[ok][keep, 0] / (w - 1) * (gx - 1)
    v = uv[ok][keep, 1] / (h - 1) * (gy - 1)
    r = r[keep]
    n, m = len(r), gx * gy
    i0 = np.clip(np.floor(u).astype(int), 0, gx - 2)
    j0 = np.clip(np.floor(v).astype(int), 0, gy - 2)
    fu, fv = u - i0, v - j0
    A = np.zeros((n, m))
    for di, dj, wt in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        np.add.at(A, (np.arange(n), (j0 + dj) * gx + i0 + di), wt)
    rows = []
    for j in range(gy):
        for i in range(gx):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < gx and j + dj < gy:
                    row = np.zeros(m)
                    row[j * gx + i], row[(j + dj) * gx + i + di] = -1.0, 1.0
                    rows.append(row)
    L = np.array(rows) * np.sqrt(smooth * n / 50)
    M = np.vstack([A, L, ridge * np.eye(m)])
    x = np.linalg.lstsq(M, np.r_[r, np.zeros(len(L) + m)], rcond=None)[0]
    xs = np.linspace(0, gx - 1, w, dtype=np.float32)
    ys = np.linspace(0, gy - 1, h, dtype=np.float32)
    mx, my = np.meshgrid(xs, ys)
    return cv2.remap(x.reshape(gy, gx).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
