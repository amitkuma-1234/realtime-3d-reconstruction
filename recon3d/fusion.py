"""TSDF fusion (Open3D) of aligned depth maps into a mesh, plus mesh export."""
from __future__ import annotations

import numpy as np
import open3d as o3d


class TSDFFusion:
    def __init__(self, width: int, height: int, K: np.ndarray, voxel: float, trunc_mult: float = 4.0,
                 max_depth: float = 3.0):
        self.intr = o3d.camera.PinholeCameraIntrinsic(width, height, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        self.voxel = voxel
        self.max_depth = max_depth
        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel, sdf_trunc=trunc_mult * voxel,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        self.frames = 0

    def integrate(self, bgr: np.ndarray, depth: np.ndarray, T_cw: np.ndarray) -> None:
        """depth in the same units as the pose translation; 0 = invalid."""
        color = o3d.geometry.Image(np.ascontiguousarray(bgr[:, :, ::-1]))
        d = o3d.geometry.Image(np.ascontiguousarray(depth.astype(np.float32)))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, d, depth_scale=1.0, depth_trunc=self.max_depth, convert_rgb_to_intensity=False)
        self.volume.integrate(rgbd, self.intr, T_cw)  # Open3D expects world-to-camera extrinsics
        self.frames += 1

    def mesh(self) -> o3d.geometry.TriangleMesh:
        m = self.volume.extract_triangle_mesh()
        m.compute_vertex_normals()
        return m

    def point_cloud(self) -> o3d.geometry.PointCloud:
        return self.volume.extract_point_cloud()


def clean_mesh(mesh: o3d.geometry.TriangleMesh, min_cluster_ratio: float = 0.02) -> o3d.geometry.TriangleMesh:
    """Drop small floating fragments (typical depth-edge artefacts)."""
    if len(mesh.triangles) == 0:
        return mesh
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    keep = counts[labels] >= max(50, min_cluster_ratio * counts.max())
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def decimate(mesh: o3d.geometry.TriangleMesh, max_triangles: int) -> o3d.geometry.TriangleMesh:
    if len(mesh.triangles) <= max_triangles:
        return mesh
    m = mesh.simplify_quadric_decimation(max_triangles)
    m.compute_vertex_normals()
    return m


def export_glb(mesh: o3d.geometry.TriangleMesh, path: str, transform: np.ndarray | None = None) -> None:
    """Write a binary glTF (viewable in browsers, three.js, <model-viewer> AR on phones).
    glTF is y-up / camera looks down -z, so OpenCV-style y-down, z-forward coordinates are flipped."""
    import trimesh

    V = np.asarray(mesh.vertices)
    if transform is not None:
        V = V @ transform[:3, :3].T + transform[:3, 3]
    V = V * np.array([1.0, -1.0, -1.0])
    C = (np.asarray(mesh.vertex_colors) * 255).clip(0, 255).astype(np.uint8) if mesh.has_vertex_colors() else None
    tm = trimesh.Trimesh(vertices=V, faces=np.asarray(mesh.triangles), vertex_colors=C, process=False)
    tm.export(path)


_RAYS: dict = {}


def _rays(K: np.ndarray, h: int, w: int, stride: int) -> np.ndarray:
    """Unit-depth viewing rays (3, N) float32 for the pixels of a stride grid, cached."""
    key = (h, w, stride, *np.round(K[:2, :3].ravel(), 6))
    if key not in _RAYS:
        v, u = np.mgrid[0:h:stride, 0:w:stride].astype(np.float32)
        _RAYS.clear()
        _RAYS[key] = np.stack([((u - K[0, 2]) / K[0, 0]).ravel(), ((v - K[1, 2]) / K[1, 1]).ravel(),
                               np.ones(u.size, np.float32)]).astype(np.float32)
    return _RAYS[key]


def consistency_filter(depth: np.ndarray, T_cw: np.ndarray, neighbours: list[tuple[np.ndarray, np.ndarray]],
                       K: np.ndarray, rel_tol: float = 0.05, min_agree: int = 1, stride: int = 2) -> np.ndarray:
    """Multi-view check: keep a pixel only if, re-projected into at least `min_agree` neighbouring
    keyframes, its depth agrees with the depth those keyframes predicted (within rel_tol).
    Removes regions where per-frame network predictions disagree, which TSDF averaging would blur.
    The test runs on a stride x stride grid and its verdict is shared by each block (4x faster)."""
    if not neighbours:
        return depth
    h, w = depth.shape
    z = np.ascontiguousarray(depth[::stride, ::stride], dtype=np.float32).reshape(-1)
    valid = np.flatnonzero(z > 0)
    zv = z[valid]
    rays = _rays(K, h, w, stride)[:, valid]
    T_wc = np.linalg.inv(T_cw)
    fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))  # python floats keep float32
    agree = np.zeros(len(valid), np.int32)
    for d_j, T_j in neighbours:
        T = (T_j @ T_wc).astype(np.float32)
        Q = (T[:3, :3] @ rays) * zv + T[:3, 3:4]  # neighbour-camera coordinates of every valid pixel
        zq = Q[2]
        front = zq > 1e-6
        inv = np.float32(1.0) / np.where(front, zq, np.float32(1.0))
        ui = np.rint(Q[0] * inv * fx + cx).astype(np.int32)
        vi = np.rint(Q[1] * inv * fy + cy).astype(np.int32)
        inside = front & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        zj = d_j.reshape(-1)[np.where(inside, vi * w + ui, 0)]
        agree += inside & (zj > 0) & (np.abs(zj - zq) < rel_tol * zq)
    keep = np.zeros(z.size, bool)
    keep[valid[agree >= min_agree]] = True
    hs, ws = -(-h // stride), -(-w // stride)
    keep = np.repeat(np.repeat(keep.reshape(hs, ws), stride, 0), stride, 1)[:h, :w]
    return np.where(keep, depth, 0).astype(depth.dtype, copy=False)


def level_transform(mesh: o3d.geometry.TriangleMesh, up_hint=(0.0, -1.0, 0.0), n_planes: int = 3,
                    dist: float | None = None, seed: int = 0) -> np.ndarray:
    """4x4 rigid transform that makes the dominant horizontal plane (desk, floor) level.

    The SLAM world frame is just the first camera's orientation, so a scan is usually tilted.
    The largest planes are found with RANSAC; the one whose normal is closest to the up direction
    of that first camera (`up_hint`, -y in OpenCV coordinates) is taken as horizontal and rotated so
    its normal is exactly `up_hint`, then the plane is moved to height 0 under the mesh centre.
    Returns identity when no plane is found."""
    up = np.asarray(up_hint, float)
    up /= np.linalg.norm(up)
    pcd = o3d.geometry.PointCloud(mesh.vertices)
    if len(pcd.points) < 100:
        return np.eye(4)
    if len(pcd.points) > 200_000:
        pcd = pcd.random_down_sample(200_000 / len(pcd.points))
    ext = np.linalg.norm(pcd.get_max_bound() - pcd.get_min_bound())
    dist = dist or 0.005 * ext
    o3d.utility.random.seed(seed)
    best = None
    rest = pcd
    for _ in range(n_planes):
        if len(rest.points) < 100:
            break
        (a, b, c, d), inl = rest.segment_plane(dist, 3, 1000)
        n = np.array([a, b, c])
        if np.dot(n, up) < 0:
            n, d = -n, -d
        cos = float(np.dot(n, up))
        if cos > 0.5 and (best is None or len(inl) > 0.3 * best[2] and cos > best[3]):
            best = (n, d, len(inl), cos, np.asarray(rest.points)[inl])
        rest = rest.select_by_index(inl, invert=True)
    if best is None:
        return np.eye(4)
    n, _, _, _, P = best
    # least-squares refit on the RANSAC inliers (RANSAC returns the best 3-point sample)
    c0 = P.mean(0)
    n_ls = np.linalg.svd(P - c0, full_matrices=False)[2][-1]
    n = n_ls if np.dot(n_ls, n) > 0 else -n_ls
    d = -float(np.dot(n, c0))
    # rotation taking n onto up (Rodrigues)
    v = np.cross(n, up)
    s, c = np.linalg.norm(v), float(np.dot(n, up))
    if s < 1e-9:
        R = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    T = np.eye(4)
    T[:3, :3] = R
    centre = R @ mesh.get_center()
    # plane: n.x + d = 0  ->  after rotation: up.y + d = 0, so the plane sits at up-coordinate -d
    T[:3, 3] = -centre + up * (np.dot(centre, up) + d)  # centre above the origin, plane through it
    return T
