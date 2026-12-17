import numpy as np

from recon3d.align import disparity_to_depth, fit_scale_shift, local_scale_field, sample_at


def test_fit_scale_shift_recovers_affine_with_outliers():
    rng = np.random.default_rng(0)
    z = rng.uniform(0.5, 4.0, 400)
    s_true, b_true = 0.8, 0.05
    disp = (1 / z - b_true) / s_true
    z_obs = z * (1 + rng.normal(0, 0.01, z.size))
    bad = rng.choice(z.size, 60, replace=False)  # 15 % gross outliers (wrong matches)
    z_obs[bad] = rng.uniform(0.3, 6.0, bad.size)
    a = fit_scale_shift(disp, z_obs)
    assert a.ok
    assert abs(a.scale - s_true) / s_true < 0.03
    assert abs(a.shift - b_true) < 0.01
    assert a.rel_error < 0.02


def test_fit_scale_shift_rejects_too_few_points():
    a = fit_scale_shift(np.array([1.0, 2.0]), np.array([1.0, 0.5]))
    assert not a.ok


def test_disparity_to_depth_masks_far_and_invalid():
    from recon3d.align import AlignResult

    disp = np.array([[1.0, 0.1, -5.0]], np.float32)
    z = disparity_to_depth(disp, AlignResult(1.0, 0.0, 10, 10, 0.0), max_depth=5.0)
    assert z[0, 0] == 1.0
    assert z[0, 1] == 0.0  # 10 m > max depth
    assert z[0, 2] == 0.0  # negative inverse depth


def test_sample_at_uses_pixel_centres():
    img = np.arange(20, dtype=np.float32).reshape(4, 5)
    v = sample_at(img, np.array([[2.0, 1.0], [2.5, 1.0], [2.0, 1.5]]))
    np.testing.assert_allclose(v, [7.0, 7.5, 9.5])


def test_local_scale_field_recovers_smooth_distortion():
    h, w = 120, 160
    true_depth = np.full((h, w), 2.0, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    ramp = 0.15 * (xx / (w - 1) - 0.5)  # network bends a flat wall: +-7.5 % from left to right
    pred = true_depth * np.exp(-ramp)
    rng = np.random.default_rng(1)
    uv = np.c_[rng.uniform(0, w - 1, 300), rng.uniform(0, h - 1, 300)]
    z = sample_at(true_depth, uv)
    field = local_scale_field(pred.astype(np.float32), uv, z, grid=(4, 3))
    corrected = pred * np.exp(field)
    before = np.abs(pred / true_depth - 1)
    after = np.abs(corrected / true_depth - 1)
    assert before.max() > 0.07
    # regularised fit: most, not all, of the bend is removed
    assert after.max() < 0.4 * before.max()
    assert after.mean() < 0.3 * before.mean()
