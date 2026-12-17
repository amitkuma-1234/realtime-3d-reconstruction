"""Streaming monocular 3D reconstruction.

tracking thread   video frame -> monocular SLAM (camera pose + sparse map)          [vslam]
mapping thread    keyframe    -> Depth Anything V2 (relative depth, GPU)            [depth.py]
                              -> scale/shift alignment to the SLAM map points       [align.py]
                              -> smooth local scale correction from the same points [align.py]
                              -> edge + multi-view consistency filtering            [fusion.py]
                              -> TSDF fusion -> mesh                                [fusion.py]

The two threads only share immutable snapshots: when a keyframe is ready to be fused the
tracking thread copies its pose, its neighbours' poses and the sparse SLAM depths into a job;
the mapping thread never reads the live SLAM map. PyTorch, OpenCV and Open3D release the GIL
during heavy work, so depth inference and fusion overlap with tracking.

Keyframe poses keep improving while local bundle adjustment runs, so live fusion lags a few
keyframes behind; `finalize()` runs global bundle adjustment and re-fuses everything with the
final poses."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from vslam import PinholeCamera, SLAMConfig, VisualSLAM
from vslam.geometry import project

from .align import AlignResult, disparity_to_depth, fit_scale_shift, local_scale_field, sample_at
from .fusion import TSDFFusion, clean_mesh, consistency_filter


@dataclass
class KeyframeRecord:
    frame_id: int
    timestamp: float
    jpeg: bytes  # undistorted colour image
    disp: np.ndarray | None = None  # relative disparity from the network (float16), filled by the mapper
    align: AlignResult | None = None
    integrated: bool = False
    submitted: bool = False

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)


@dataclass
class ReconConfig:
    voxel_per_depth: float = 1 / 200  # voxel = median scene depth / 200
    max_depth_mult: float = 2.5  # ignore depth beyond 2.5x the median scene depth
    edge_threshold: float = 0.06  # drop pixels where |grad log z| is larger (depth discontinuities)
    fusion_lag: int = 4  # integrate a keyframe once this many newer keyframes exist
    min_inliers: int = 30
    local_grid: tuple[int, int] | None = (4, 3)  # None = only a global scale/shift per keyframe
    consistency_neighbours: int = 2  # keyframes on each side used for the multi-view check (0 = off)
    consistency_tol: float = 0.05
    async_mapping: bool = True  # depth + fusion on a background thread
    slam: SLAMConfig = field(default_factory=SLAMConfig)


# sparse SLAM depth and pose of keyframes, frozen at the moment a fusion job is created
Snapshot = dict  # kid -> (uv (N,2), z (N,), T_cw (4,4))


class Reconstructor:
    def __init__(self, camera: PinholeCamera, depth_model, config: ReconConfig | None = None):
        self.cam = camera
        self.K = camera.K
        self.cfg = config or ReconConfig()
        self.slam = VisualSLAM(camera, self.cfg.slam)
        self.depth = depth_model
        self.records: dict[int, KeyframeRecord] = {}
        self.fusion: TSDFFusion | None = None
        self.scene_depth: float | None = None
        self.timings = {"slam": [], "depth": [], "fusion": []}
        self._depth_cache: dict[int, np.ndarray | None] = {}
        self._maps = cv2.initUndistortRectifyMap(self.K, camera.dist, None, self.K, (camera.width, camera.height),
                                                 cv2.CV_32FC1) if np.any(camera.dist) else None
        self._valid = None  # pixels of the undistorted image that come from inside the sensor
        if self._maps is not None:
            mx, my = self._maps
            inside = (mx >= 0) & (mx <= camera.width - 1) & (my >= 0) & (my <= camera.height - 1)
            self._valid = cv2.erode(inside.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        self._jobs: queue.Queue | None = None
        self._worker: threading.Thread | None = None
        self._error: BaseException | None = None

    # ------------------------------------------------------------- stream
    def process(self, image: np.ndarray, timestamp: float):
        if self._error is not None:
            raise RuntimeError("mapping thread failed") from self._error
        r = self.slam.process(image, timestamp)
        self.timings["slam"].append(r.ms)
        if r.is_keyframe and r.frame_id in self.slam.keyframes and r.frame_id not in self.records:
            # the initial map creates two keyframes at once; the first one's image is gone,
            # so only the current frame is recorded
            und = self._undistort(image)
            ok, jpg = cv2.imencode(".jpg", und, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.records[r.frame_id] = KeyframeRecord(r.frame_id, timestamp, jpg.tobytes())
            self._submit(self._predict_depth, r.frame_id, und)
            self._fuse_settled()
        return r

    def _submit(self, fn, *args) -> None:
        if not self.cfg.async_mapping:
            fn(*args)
            return
        if self._worker is None:
            self._jobs = queue.Queue()
            self._worker = threading.Thread(target=self._mapping_loop, name="mapping", daemon=True)
            self._worker.start()
        self._jobs.put((fn, args))

    def _mapping_loop(self) -> None:
        while True:
            fn, args = self._jobs.get()
            try:
                if self._error is None:
                    fn(*args)
            except BaseException as e:  # surfaced in the tracking thread
                self._error = e
            finally:
                self._jobs.task_done()

    def wait(self) -> None:
        """Block until the mapping thread has processed every submitted job."""
        if self._jobs is not None:
            self._jobs.join()
        if self._error is not None:
            raise RuntimeError("mapping thread failed") from self._error

    def _undistort(self, image):
        return cv2.remap(image, *self._maps, cv2.INTER_LINEAR) if self._maps is not None else image

    def _predict_depth(self, kid: int, und: np.ndarray) -> None:
        t0 = time.perf_counter()
        disp = self.depth.predict(und)
        self.timings["depth"].append((time.perf_counter() - t0) * 1000)
        self.records[kid].disp = disp.astype(np.float16)

    # -------------------------------------------- reads of the SLAM state (tracking thread)
    def _sparse_depth(self, kid: int):
        kf = self.slam.keyframes[kid]
        idx = np.flatnonzero(kf.pids >= 0)
        pts = [self.slam.points[p] for p in kf.pids[idx]]
        keep = [i for i, p in enumerate(pts) if not p.bad]
        if len(keep) < 10:
            return None, None
        X = np.array([pts[i].xyz for i in keep])
        uv = kf.kps[idx[keep]]
        _, z = project(self.K, kf.T_cw, X)
        good = z > 0
        return uv[good], z[good]

    def _neighbours(self, kid: int) -> list[int]:
        n = self.cfg.consistency_neighbours
        if n <= 0:
            return []
        order = [k for k in self.slam.keyframes if k in self.records]
        i = order.index(kid)
        return order[max(0, i - n): i] + order[i + 1: i + 1 + n]

    def _snapshot(self, kid: int) -> Snapshot:
        return {k: (*self._sparse_depth(k), self.slam.keyframes[k].T_cw.copy()) for k in [kid, *self._neighbours(kid)]}

    # -------------------------------------------- pure functions of a snapshot (mapping thread)
    def _align(self, rec: KeyframeRecord, uv, z) -> AlignResult | None:
        if uv is None or rec.disp is None:
            return None
        a = fit_scale_shift(sample_at(rec.disp.astype(np.float32), uv), z)
        if self.scene_depth is None and a.ok:
            self.scene_depth = float(np.median(z))
        return a if a.ok and a.n_inliers >= self.cfg.min_inliers else None

    def _depth_from(self, rec: KeyframeRecord, uv, z) -> np.ndarray | None:
        """Dense depth in SLAM units for one keyframe, with depth discontinuities removed."""
        if rec.frame_id in self._depth_cache:
            return self._depth_cache[rec.frame_id]
        rec.align = self._align(rec, uv, z)
        if rec.align is None or not self.scene_depth:
            return None  # not cached: a later snapshot may have enough points
        max_depth = self.cfg.max_depth_mult * self.scene_depth
        d = disparity_to_depth(rec.disp.astype(np.float32), rec.align, max_depth)
        if self.cfg.local_grid:
            corr = local_scale_field(d, uv, z, self.cfg.local_grid)
            if corr is not None:
                d = d * np.exp(corr)
                d[d > max_depth] = 0
        logd = np.log(np.maximum(d, 1e-6))
        gx = cv2.Sobel(logd, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(logd, cv2.CV_32F, 0, 1, ksize=3) / 8
        d[np.hypot(gx, gy) > self.cfg.edge_threshold] = 0
        if self._valid is not None:
            d[~self._valid] = 0  # black border left by undistortion: the network's depth there is meaningless
        self._depth_cache[rec.frame_id] = d
        return d

    def _fused_from(self, kid: int, snap: Snapshot) -> np.ndarray | None:
        uv, z, T = snap[kid]
        d = self._depth_from(self.records[kid], uv, z)
        if d is None:
            return None
        nbrs = []
        for k, (uv_k, z_k, T_k) in snap.items():
            if k != kid:
                d_k = self._depth_from(self.records[k], uv_k, z_k)
                if d_k is not None:
                    nbrs.append((d_k, T_k))
        return consistency_filter(d, T, nbrs, self.K, self.cfg.consistency_tol)

    def _ensure_fusion(self):
        if self.fusion is None and self.scene_depth:
            self.fusion = TSDFFusion(self.cam.width, self.cam.height, self.K,
                                     voxel=self.scene_depth * self.cfg.voxel_per_depth,
                                     max_depth=self.cfg.max_depth_mult * self.scene_depth)
        return self.fusion

    def _integrate(self, kid: int, snap: Snapshot) -> None:
        t0 = time.perf_counter()
        d = self._fused_from(kid, snap)
        if d is None or not self._ensure_fusion():
            return
        self.fusion.integrate(self.records[kid].image(), d, snap[kid][2])
        self.timings["fusion"].append((time.perf_counter() - t0) * 1000)
        self.records[kid].integrated = True

    def _fuse_settled(self) -> None:
        ids = [k for k in self.slam.keyframes if k in self.records]
        for kid in ids[: max(0, len(ids) - self.cfg.fusion_lag)]:
            rec = self.records[kid]
            if not rec.submitted:
                rec.submitted = True
                self._submit(self._integrate, kid, self._snapshot(kid))

    # ------------------------------------------- convenience (current state, mapper idle)
    def depth_map(self, rec: KeyframeRecord) -> np.ndarray | None:
        """Aligned, edge-filtered depth (SLAM units) of a keyframe with the current map."""
        return self._depth_from(rec, *self._sparse_depth(rec.frame_id))

    def fused_depth(self, rec: KeyframeRecord) -> np.ndarray | None:
        """Depth that goes into the TSDF: depth_map() after the multi-view consistency check."""
        return self._fused_from(rec.frame_id, self._snapshot(rec.frame_id))

    # -------------------------------------------------------------- final
    def finalize(self, global_ba: bool = True, refuse: bool = True):
        """Global bundle adjustment, then re-fuse every keyframe with the final poses."""
        self.wait()
        if global_ba:
            self.slam.global_bundle_adjustment()
        self._depth_cache.clear()  # poses and map points moved: re-align every keyframe
        if refuse:
            self.fusion = None
            for rec in self.records.values():
                rec.integrated = False
        for kid, rec in self.records.items():
            if not rec.integrated and kid in self.slam.keyframes:
                self._integrate(kid, self._snapshot(kid))
        return self.mesh()

    def mesh(self):
        if self.fusion is None:
            return None
        return clean_mesh(self.fusion.mesh())

    def stats(self) -> dict:
        t = {k: (round(float(np.mean(v)), 1) if v else None) for k, v in self.timings.items()}
        aligned = [r.align.rel_error for r in self.records.values() if r.align]
        return {
            "keyframes": len(self.slam.keyframes),
            "fused_keyframes": sum(r.integrated for r in self.records.values()),
            "ms_slam_per_frame": t["slam"],
            "ms_depth_per_keyframe": t["depth"],
            "ms_fusion_per_keyframe": t["fusion"],
            "median_align_error": round(float(np.median(aligned)), 4) if aligned else None,
        }
