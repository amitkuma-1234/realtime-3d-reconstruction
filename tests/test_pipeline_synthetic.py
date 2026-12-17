"""End to end on a ray-traced room: SLAM poses + a stand-in depth network whose output
has the same ambiguity as Depth Anything (unknown scale and shift in disparity, plus noise)."""
import numpy as np
import pytest
from vslam.dataset import associate
from vslam.geometry import camera_center, umeyama
from vslam.synthetic import BoxRoom, default_camera, orbit_trajectory

from recon3d.evaluate import sample_surface
from recon3d.pipeline import ReconConfig, Reconstructor


class AffineDisparityModel:
    """Returns 3 * (1/z) + 0.1 with 1 % noise: 'relative depth' the pipeline must align.
    The true depth is looked up by image content, so it also works from the mapping thread."""

    def __init__(self):
        self.depths = {}
        self.rng = np.random.default_rng(0)

    def predict(self, bgr):
        z = self.depths[bgr.tobytes()[::997]]
        disp = np.where(z > 0, 3.0 / np.maximum(z, 1e-6) + 0.1, 0.0)
        return (disp * (1 + self.rng.normal(0, 0.01, disp.shape))).astype(np.float32)


@pytest.fixture(scope="module", params=[True, False], ids=["async", "sync"])
def reconstruction(request):
    cam = default_camera()
    room = BoxRoom(seed=3)
    poses = orbit_trajectory(150, radius=0.6)
    model = AffineDisparityModel()
    rec = Reconstructor(cam, model, ReconConfig(async_mapping=request.param))
    for i, T in enumerate(poses):
        img, depth = room.render(cam, T)
        model.depths[img.tobytes()[::997]] = depth
        rec.process(img, i / 30)
    mesh = rec.finalize()
    return rec, mesh, poses


def test_mapping_errors_reach_the_caller():
    class Broken:
        def predict(self, bgr):
            raise ValueError("boom")

    cam = default_camera()
    room = BoxRoom(seed=3)
    rec = Reconstructor(cam, Broken())
    with pytest.raises(RuntimeError, match="mapping thread failed"):
        for i, T in enumerate(orbit_trajectory(150, radius=0.6)):
            rec.process(room.render(cam, T)[0], i / 30)
        rec.finalize()


def test_keyframes_are_fused(reconstruction):
    rec, mesh, _ = reconstruction
    s = rec.stats()
    assert s["keyframes"] >= 3
    assert s["fused_keyframes"] >= 0.8 * len(rec.records)
    assert s["median_align_error"] < 0.03
    assert mesh is not None and len(mesh.triangles) > 1000


def test_mesh_lies_on_the_room_walls(reconstruction):
    rec, mesh, poses = reconstruction
    kfs = list(rec.slam.keyframes.values())
    ts = np.arange(len(poses)) / 30
    pairs = associate(np.array([k.timestamp for k in kfs]), ts)
    src = np.array([camera_center(kfs[i].T_cw) for i, _ in pairs])
    dst = np.array([camera_center(poses[j]) for _, j in pairs])
    s, R, t = umeyama(src, dst, with_scale=True)
    P = s * sample_surface(mesh, 20000) @ R.T + t
    half = np.array([4.0, 2.5, 4.0])
    dist = np.min(np.abs(np.abs(P) - half), axis=1)
    assert np.median(dist) < 0.05, np.median(dist)
    assert np.mean(dist < 0.15) > 0.9
