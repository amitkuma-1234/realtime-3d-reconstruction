"""Run the reconstruction over a frame source and write all outputs.
Shared by the CLI (`python -m recon3d`) and the REST API."""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np
from vslam import PinholeCamera
from vslam.evaluate import evaluate, trajectory_to_tum

from .fusion import decimate, export_glb, level_transform
from .pipeline import ReconConfig, Reconstructor


def run(frames, camera: PinholeCamera, out_dir: str, depth_model, config: ReconConfig | None = None, gt=None,
        video_out: bool = False, max_triangles: int = 300_000, log_every: int = 100, name: str = "sequence",
        progress=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rec = Reconstructor(camera, depth_model, config)
    writer, last_depth, shown_kf = None, None, None
    t0 = time.perf_counter()
    count = 0
    for fd in frames:
        r = rec.process(fd.image, fd.timestamp)
        count += 1
        if video_out:
            ready = [k for k, kr in rec.records.items() if kr.disp is not None]  # depth arrives asynchronously
            if ready and ready[-1] != shown_kf:
                shown_kf = ready[-1]
                d = rec.records[shown_kf].disp.astype(np.float32)
                valid = rec._valid if rec._valid is not None else np.ones(d.shape, bool)
                lo, hi = np.percentile(d[valid], [1, 99])
                last_depth = cv2.applyColorMap((np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8),
                                               cv2.COLORMAP_TURBO)
                last_depth[~valid] = 0
            left = fd.image.copy()
            for u, v in r.tracked_uv.astype(int):
                cv2.circle(left, (u, v), 2, (0, 255, 0), -1)
            right = last_depth if last_depth is not None else np.zeros_like(left)
            frame = np.hstack([left, cv2.resize(right, (left.shape[1], left.shape[0]))])
            fused = sum(kr.integrated for kr in rec.records.values())
            cv2.putText(frame, f"{r.state}  keyframes {len(rec.slam.keyframes)}  fused {fused}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "AI depth (latest keyframe)", (left.shape[1] + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(os.path.join(out_dir, "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         30, (w, h))
            writer.write(frame)
        if progress:
            progress(count)
        if log_every and count % log_every == 0:
            s = rec.stats()
            print(f"[{count}] {r.state:9s} keyframes={s['keyframes']} fused={s['fused_keyframes']} "
                  f"slam={s['ms_slam_per_frame']}ms depth={s['ms_depth_per_keyframe']}ms/kf", flush=True)
    if writer is not None:
        writer.release()
    stream_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    mesh = rec.finalize()
    finalize_s = time.perf_counter() - t1
    summary = {
        "sequence": name,
        "frames": count,
        "stream_fps": round(count / max(stream_s, 1e-9), 2),
        "finalize_s": round(finalize_s, 1),
        **rec.stats(),
    }
    traj = rec.slam.refined_trajectory()
    with open(os.path.join(out_dir, "trajectory_tum.txt"), "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw (camera-to-world, arbitrary monocular scale)\n")
        f.write("\n".join(trajectory_to_tum(traj)) + "\n")
    if gt is not None and len(traj) >= 3:
        summary["trajectory"] = evaluate(traj, *gt, n_frames=count)[0].as_dict()

    if mesh is not None and len(mesh.triangles):
        import open3d as o3d

        o3d.io.write_triangle_mesh(os.path.join(out_dir, "mesh.ply"), mesh)
        small = decimate(mesh, max_triangles)
        level = level_transform(mesh)  # GLB only: desk/floor level, so it sits flat in viewers and AR
        export_glb(small, os.path.join(out_dir, "mesh.glb"), transform=level)
        summary.update(vertices=len(mesh.vertices), triangles=len(mesh.triangles), glb_triangles=len(small.triangles),
                       voxel=rec.fusion.voxel)
    else:
        summary["error"] = "no mesh: SLAM did not initialise or no keyframe could be aligned"
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    summary["_reconstructor"] = rec
    return summary
