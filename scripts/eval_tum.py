"""Benchmark on a TUM RGB-D sequence.

The pipeline only ever sees the RGB video. The Kinect depth and motion-capture
poses that come with TUM are used here as ground truth, to answer two questions:

1. How good is the dense depth (AI depth aligned to the SLAM map) per keyframe?
2. How good is the fused mesh, and how much of the error comes from the poses vs the depth?
   -> ablation: {AI depth, Kinect depth} x {SLAM poses, ground-truth poses},
      all scored against Kinect depth + ground-truth poses.

Monocular SLAM has no metric scale, so the SLAM keyframe trajectory is aligned to the
ground truth with one Sim(3) for the whole sequence (standard practice, as for ATE).

usage: python scripts/eval_tum.py <tum_sequence_dir> --out results/fr1_xyz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vslam import tum_camera  # noqa: E402
from vslam.dataset import TUMSequence, associate, read_tum_list  # noqa: E402
from vslam.evaluate import gt_T_cw  # noqa: E402
from vslam.geometry import camera_center, umeyama  # noqa: E402

from recon3d.depth import DepthEstimator  # noqa: E402
from recon3d.evaluate import depth_metrics, fit_depth_to_gt, mesh_metrics, sample_surface, sim3_pose  # noqa: E402
from recon3d.fusion import TSDFFusion, clean_mesh  # noqa: E402
from recon3d.pipeline import ReconConfig, Reconstructor  # noqa: E402


def load_kinect_depth(root, rgb_ts):
    """Kinect depth (metres) for each RGB timestamp, or None when no frame is close enough."""
    rows = read_tum_list(os.path.join(root, "depth.txt"))
    d_ts = np.array([r[0] for r in rows])
    pairs = dict(associate(np.asarray(rgb_ts), d_ts))
    out = {}
    for i, t in enumerate(rgb_ts):
        if i in pairs:
            out[t] = os.path.join(root, rows[pairs[i]][1][0])
    return out


def read_depth(path, maps):
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0  # TUM depth scale
    if maps is not None:
        d = cv2.remap(d, *maps, cv2.INTER_NEAREST)
    return d


def fuse(items, cam, voxel, max_depth):
    """items: (bgr, depth_m, T_cw in the ground-truth frame)."""
    f = TSDFFusion(cam.width, cam.height, cam.K, voxel=voxel, max_depth=max_depth)
    for bgr, depth, T in items:
        f.integrate(bgr, depth, T)
    return clean_mesh(f.mesh())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sequence")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxel", type=float, default=0.01, help="TSDF voxel in metres for all variants")
    ap.add_argument("--model", default="base", help="small | base | large | HuggingFace id")
    ap.add_argument("--no-local", action="store_true", help="ablation: global scale/shift only")
    ap.add_argument("--no-consistency", action="store_true", help="ablation: no multi-view check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seq = TUMSequence(args.sequence)
    cam = tum_camera(seq.name)
    gt_ts, gt_poses = seq.gt
    depth_files = load_kinect_depth(args.sequence, [t for t, _ in seq.rgb])

    print(f"[{seq.name}] streaming {len(seq)} frames ...", flush=True)
    cfg = ReconConfig(local_grid=None if args.no_local else (4, 3),
                      consistency_neighbours=0 if args.no_consistency else 2)
    rec = Reconstructor(cam, DepthEstimator(args.model), cfg)
    t0 = time.perf_counter()
    for fd in seq.frames():
        rec.process(fd.image, fd.timestamp)
    stream_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    rec.finalize()
    finalize_s = time.perf_counter() - t0
    stats = rec.stats()
    print("stream", round(len(seq) / stream_s, 2), "fps", stats, flush=True)

    # ---- Sim(3): SLAM frame -> ground-truth frame, from keyframe positions
    kfs = [rec.slam.keyframes[k] for k in rec.slam.keyframes]
    kf_ts = np.array([k.timestamp for k in kfs])
    pairs = associate(kf_ts, gt_ts)
    src = np.array([camera_center(kfs[i].T_cw) for i, _ in pairs])
    dst = gt_poses[[j for _, j in pairs], :3]
    s, R, t = umeyama(src, dst, with_scale=True)
    kf_ate = float(np.sqrt(np.mean(np.sum(((s * (R @ src.T)).T + t - dst) ** 2, axis=1))))
    gt_of = {kfs[i].id: gt_T_cw(gt_poses[j]) for i, j in pairs}

    # ---- per-keyframe depth evaluation + inputs for the four fusion variants
    rows, variants = [], {k: [] for k in ("ai_slam", "ai_gt", "kinect_slam", "kinect_gt")}
    for kid, r in rec.records.items():
        if kid not in gt_of or r.timestamp not in depth_files or rec.depth_map(r) is None:
            continue
        bgr = r.image()
        ai = rec.depth_map(r) * s  # SLAM units -> metres
        ai_fused = rec.fused_depth(r) * s
        kin = read_depth(depth_files[r.timestamp], rec._maps)
        m_ai = depth_metrics(ai, kin)
        m_or = depth_metrics(fit_depth_to_gt(r.disp.astype(np.float32), kin), kin)
        if m_ai and m_or:
            rows.append({"kf": kid, "aligned": m_ai, "oracle": m_or})
        T_slam = sim3_pose(rec.slam.keyframes[kid].T_cw, s, R, t)
        T_gt = gt_of[kid]
        variants["ai_slam"].append((bgr, ai_fused, T_slam))
        variants["ai_gt"].append((bgr, ai_fused, T_gt))
        variants["kinect_slam"].append((bgr, kin, T_slam))
        variants["kinect_gt"].append((bgr, kin, T_gt))

    def avg(key, metric):
        return float(np.mean([r[key][metric] for r in rows]))

    depth_summary = {k: {m: round(avg(k, m), 4) for m in ("abs_rel", "rmse", "delta1")} for k in ("aligned", "oracle")}
    print("depth", depth_summary, flush=True)

    # every variant is fused with the same voxel size and depth range as the pipeline uses
    max_depth = rec.cfg.max_depth_mult * rec.scene_depth * s
    meshes = {k: fuse(v, cam, args.voxel, max_depth) for k, v in variants.items()}
    import open3d as o3d

    for k, m in meshes.items():
        o3d.io.write_triangle_mesh(os.path.join(args.out, f"mesh_{k}.ply"), m)
    ref = sample_surface(meshes["kinect_gt"])
    recon = {}
    for k in ("ai_slam", "ai_gt", "kinect_slam"):
        pts = sample_surface(meshes[k])
        recon[k] = {f"{m}@{int(th * 100)}cm" if m in ("precision", "recall", "fscore") else m: round(v, 4)
                    for th in (0.05, 0.10) for m, v in mesh_metrics(pts, ref, th).items() if m != "threshold"}
        print(k, recon[k], flush=True)

    summary = {
        "sequence": seq.name,
        "frames": len(seq),
        "stream_fps": round(len(seq) / stream_s, 2),
        "finalize_s": round(finalize_s, 1),
        "pipeline": stats,
        "sim3_scale": float(s),
        "keyframe_ate_m": round(kf_ate, 4),
        "evaluated_keyframes": len(rows),
        "depth": depth_summary,
        "reconstruction": recon,
        "voxel_m": args.voxel,
        "max_depth_m": round(max_depth, 3),
        "depth_model": args.model,
        "local_correction": not args.no_local,
        "consistency_check": not args.no_consistency,
    }
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
