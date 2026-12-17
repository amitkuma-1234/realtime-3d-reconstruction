"""Command line interface.

    python -m recon3d video my_room.mp4 --hfov 68 --out results/room --video
    python -m recon3d tum path/to/rgbd_dataset_freiburg1_xyz --out results/fr1_xyz
    python -m recon3d images folder/ --fx 525 --out results/imgs
"""
from __future__ import annotations

import argparse
import json

from vslam import PinholeCamera, tum_camera
from vslam.dataset import ImageFolder, TUMSequence, VideoSource

from .depth import DepthEstimator
from .runner import run


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="recon3d", description="Real-time 3D reconstruction from a monocular video")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("video", "tum", "images"):
        p = sub.add_parser(name)
        p.add_argument("path")
        p.add_argument("--out", default="results")
        p.add_argument("--start", type=int, default=0)
        p.add_argument("--stop", type=int, default=None)
        p.add_argument("--model", default="base", help="depth model: small | base | large | HuggingFace id")
        p.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
        p.add_argument("--video", action="store_true", help="write preview.mp4 (camera + AI depth side by side)")
        p.add_argument("--max-triangles", type=int, default=300_000, help="triangle budget of mesh.glb")
        if name != "tum":
            p.add_argument("--fx", type=float)
            p.add_argument("--fy", type=float)
            p.add_argument("--cx", type=float)
            p.add_argument("--cy", type=float)
            p.add_argument("--hfov", type=float, default=65.0, help="horizontal FOV guess when fx is unknown")
    args = ap.parse_args(argv)

    gt = None
    if args.cmd == "tum":
        seq = TUMSequence(args.path)
        cam = tum_camera(seq.name)
        frames, gt, name = seq.frames(args.start, args.stop), seq.gt, seq.name
    else:
        src = VideoSource(args.path) if args.cmd == "video" else ImageFolder(args.path)
        h, w = next(src.frames(0, 1)).image.shape[:2]
        cam = PinholeCamera.from_video(w, h, args.hfov)
        if args.fx:
            k = getattr(src, "scale", 1.0)  # intrinsics are given for the original resolution
            cam = PinholeCamera(w, h, args.fx * k, (args.fy or args.fx) * k,
                                args.cx * k if args.cx else w / 2, args.cy * k if args.cy else h / 2)
        frames, name = src.frames(args.start, args.stop), args.path

    summary = run(frames, cam, args.out, DepthEstimator(args.model, device=args.device), gt=gt,
                  video_out=args.video, max_triangles=args.max_triangles, name=name)
    summary.pop("_reconstructor")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
