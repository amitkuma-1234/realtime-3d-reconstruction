"""Render a mesh to still images / a turntable GIF (used for the README figures).

    python scripts/render_turntable.py results/fr1_xyz/mesh.ply docs/fr1_xyz --frames 48
"""
import argparse
import os

import cv2
import numpy as np
import open3d as o3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("out_prefix")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--size", type=int, nargs=2, default=(960, 600))
    ap.add_argument("--elevation", type=float, default=-0.35, help="camera height (y is down in the SLAM frame)")
    ap.add_argument("--zoom", type=float, default=0.6)
    ap.add_argument("--sweep", type=float, default=70.0, help="turntable sweep in degrees (+-)")
    args = ap.parse_args()

    mesh = o3d.io.read_triangle_mesh(args.mesh)
    mesh.compute_vertex_normals()
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=args.size[0], height=args.size[1])
    vis.add_geometry(mesh)
    opt = vis.get_render_option()
    opt.mesh_show_back_face = True
    opt.light_on = False  # show the fused colours as they are
    opt.background_color = np.array([0.05, 0.07, 0.12])
    ctr = vis.get_view_control()
    center = mesh.get_center()
    frames = []
    for i in range(args.frames):
        a = np.radians(args.sweep * np.sin(2 * np.pi * i / args.frames))
        front = np.array([np.sin(a), args.elevation, -np.cos(a)])  # first camera looks along +z
        ctr.set_front(front / np.linalg.norm(front))
        ctr.set_up([0, -1, 0])
        ctr.set_lookat(center)
        ctr.set_zoom(args.zoom)
        vis.poll_events()
        vis.update_renderer()
        img = (np.asarray(vis.capture_screen_float_buffer(True)) * 255).astype(np.uint8)
        frames.append(img)
    vis.destroy_window()
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    cv2.imwrite(args.out_prefix + ".png", frames[0][:, :, ::-1])
    if args.frames > 1:
        from PIL import Image

        ims = [Image.fromarray(f).resize((args.size[0] // 2 * 1, args.size[1] // 2 * 1)) for f in frames]
        ims = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in ims]
        ims[0].save(args.out_prefix + ".gif", save_all=True, append_images=ims[1:], duration=80, loop=0, optimize=True)


if __name__ == "__main__":
    main()
