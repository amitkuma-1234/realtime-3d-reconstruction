import numpy as np

from recon3d.evaluate import mesh_metrics, sample_surface, sim3_pose
from recon3d.fusion import TSDFFusion, clean_mesh, consistency_filter, decimate

K = np.array([[200.0, 0, 80], [0, 200.0, 60], [0, 0, 1]])
W, H = 160, 120


def plane_depth(T_cw, z_wall=3.0):
    """Depth image of the wall z = z_wall (world) seen from camera T_cw."""
    R, t = T_cw[:3, :3], T_cw[:3, 3]
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)  # camera frame
    c = -R.T @ t
    d_world = rays @ R  # R^T applied to every ray
    lam = (z_wall - c[2]) / d_world[..., 2]
    return lam.astype(np.float32)  # rays have unit z, so lambda is the depth


def pose(x):
    T = np.eye(4)
    T[0, 3] = -x
    return T


def test_tsdf_fusion_of_a_wall():
    f = TSDFFusion(W, H, K, voxel=0.02, max_depth=5.0)
    img = np.full((H, W, 3), 128, np.uint8)
    for x in np.linspace(-0.3, 0.3, 5):
        T = pose(x)
        f.integrate(img, plane_depth(T), T)
    mesh = clean_mesh(f.mesh())
    V = np.asarray(mesh.vertices)
    assert len(mesh.triangles) > 500
    assert np.abs(V[:, 2] - 3.0).max() < 0.03
    small = decimate(mesh, 200)
    assert len(small.triangles) <= 200


def test_consistency_filter_drops_disagreeing_pixels():
    T0, T1 = pose(0.0), pose(0.2)
    d0, d1 = plane_depth(T0), plane_depth(T1)
    bad = d0.copy()
    bad[40:80, 60:100] *= 1.3  # a blob the neighbour does not confirm
    out = consistency_filter(bad, T0, [(d1, T1)], K, rel_tol=0.05)
    assert (out[45:75, 65:95] == 0).all()
    kept = out[:, :100] > 0  # left part is visible from the neighbour too
    assert kept.sum() > 0.6 * kept.size - 40 * 40
    assert consistency_filter(bad, T0, [], K) is bad


def test_mesh_metrics_perfect_and_shifted():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, (5000, 3))
    m = mesh_metrics(pts, pts, threshold=0.01)
    assert m["fscore"] == 1.0 and m["accuracy_median"] == 0.0
    m2 = mesh_metrics(pts + [0.2, 0, 0], pts, threshold=0.05)
    assert m2["precision"] < 0.5


def test_sample_surface_is_on_the_mesh():
    import open3d as o3d

    box = o3d.geometry.TriangleMesh.create_box(1, 2, 3)
    P = sample_surface(box, 2000)
    d = np.min(np.abs(np.c_[P, P - [1, 2, 3]]), axis=1)
    assert d.max() < 1e-9


def test_sim3_pose_maps_points_consistently():
    rng = np.random.default_rng(2)
    from vslam.geometry import rodrigues_to_R

    R = rodrigues_to_R(np.array([0.1, -0.2, 0.3]))
    t, s = np.array([0.5, -1.0, 2.0]), 2.5
    T_cw = np.eye(4)
    T_cw[:3, :3] = rodrigues_to_R(np.array([-0.3, 0.1, 0.05]))
    T_cw[:3, 3] = [0.1, 0.2, -0.3]
    X = rng.normal(size=(10, 3))
    x_cam = X @ T_cw[:3, :3].T + T_cw[:3, 3]  # SLAM units
    Y = s * X @ R.T + t  # target frame
    T2 = sim3_pose(T_cw, s, R, t)
    y_cam = Y @ T2[:3, :3].T + T2[:3, 3]
    np.testing.assert_allclose(y_cam, s * x_cam, atol=1e-9)


def test_level_transform_makes_the_tilted_floor_horizontal():
    import open3d as o3d
    from vslam.geometry import rodrigues_to_R

    from recon3d.fusion import level_transform

    floor = o3d.geometry.TriangleMesh.create_box(4.0, 0.01, 3.0)  # thin slab, normal along y
    floor.translate([-2.0, 0.5, 1.0])
    box = o3d.geometry.TriangleMesh.create_box(0.4, 0.4, 0.4)  # an object standing on it
    box.translate([0.0, 0.1, 2.0])
    scene = floor + box
    scene = scene.subdivide_midpoint(4)
    R = rodrigues_to_R(np.array([0.5, 0.0, 0.2]))  # camera was pitched down / rolled
    scene.rotate(R, center=(0, 0, 0))
    T = level_transform(scene)
    scene.transform(T)
    V = np.asarray(scene.vertices)
    floor_pts = V[np.abs(V[:, 1]) < 0.02]
    assert len(floor_pts) > 0.5 * len(V)  # the floor ended up at height 0 ...
    normal = np.linalg.svd(floor_pts - floor_pts.mean(0), full_matrices=False)[2][-1]
    assert abs(normal[1]) > 0.9999  # ... and horizontal (y is up/down)
