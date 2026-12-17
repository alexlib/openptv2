"""Unit tests for the building blocks of openptv2.nonintrusive (the end-to-end tests are in test_nonintrusive_cal.py).

Pinhole cameras with known geometry; every test checks one step against the known answer and runs in milliseconds.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openptv2.nonintrusive import sparse_tracks as st
from openptv2.nonintrusive import svoboda as sv
from openptv2.nonintrusive import wand as wd

pytestmark = pytest.mark.unit

IMX, IMY = 1280, 1024
K = np.array([[1500.0, 0, 640], [0, 1500.0, 512], [0, 0, 1]])


def _camera(yaw_deg, pitch_deg=0.0, dist=600.0):
    """(R, t) of a pinhole camera on a circle around the origin, looking at it (world -> camera: x_c = R x + t)."""
    rot = Rotation.from_euler("yx", [yaw_deg, pitch_deg], degrees=True).as_matrix()
    centre = rot @ np.array([0.0, 0.0, -dist])
    R = rot.T
    return R, -R @ centre


def _project(R, t, X, Kmat=K):
    xc = X @ R.T + t
    uv = xc @ Kmat.T
    return uv[:, :2] / uv[:, 2:3]


def _points(n, seed=0, half=80.0):
    return np.random.default_rng(seed).uniform(-half, half, (n, 3))


# ---------------------------------------------------------------- two-view geometry


def test_ransac_fundamental_finds_the_outliers_and_an_exact_F():
    R0, t0 = _camera(-20)
    R1, t1 = _camera(25, 10)
    X = _points(80)
    p0, p1 = _project(R0, t0, X), _project(R1, t1, X)
    rng = np.random.default_rng(1)
    bad = np.zeros(len(X), bool)
    bad[rng.choice(len(X), 12, replace=False)] = True
    p1[bad] += rng.uniform(40, 80, (bad.sum(), 2)) * rng.choice([-1, 1], (bad.sum(), 2))
    F, inl = sv.ransac_fundamental(p0, p1, thresh_px=2.0, seed=0)
    np.testing.assert_array_equal(inl, ~bad)
    assert sv._sampson_distance(F, p0[~bad], p1[~bad]).max() < 1e-3
    with pytest.raises(ValueError, match="at least 8"):
        sv.ransac_fundamental(p0[:7], p1[:7])


def test_essential_decomposition_recovers_the_relative_pose():
    R0, t0 = _camera(0)
    R1, t1 = _camera(35, -8)
    X = _points(60, seed=2)
    p0, p1 = _project(R0, t0, X), _project(R1, t1, X)
    F = sv._eight_point_F(p0, p1)
    R, t, Xr = sv._decompose_essential_cheirality(F, K, K, p0, p1)
    R_true = R1 @ R0.T  # camera 0 -> camera 1
    t_true = t1 - R_true @ t0
    np.testing.assert_allclose(R, R_true, atol=1e-6)
    np.testing.assert_allclose(t / np.linalg.norm(t), t_true / np.linalg.norm(t_true), atol=1e-6)
    assert (Xr[:, 2] > 0).all()  # in front of camera 0


def test_rq_decomposition_gives_positive_intrinsics_and_a_rotation():
    R_true = Rotation.from_euler("xyz", [10, -25, 5], degrees=True).as_matrix()
    Kr, R = sv._rq_decomposition(-3.0 * K @ R_true)  # any scale and sign
    np.testing.assert_allclose(Kr, K, atol=1e-9)
    np.testing.assert_allclose(R, R_true, atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(3)
    src = rng.normal(0, 50, (6, 3))
    R_true = Rotation.from_euler("zyx", [30, 10, -40], degrees=True).as_matrix()
    dst = 2.5 * src @ R_true.T + [10.0, -4.0, 300.0]
    s, R, t = sv._umeyama_align(src, dst)
    assert s == pytest.approx(2.5)
    np.testing.assert_allclose(R, R_true, atol=1e-12)
    np.testing.assert_allclose(t, [10.0, -4.0, 300.0], atol=1e-9)


def test_dlt_triangulation_is_exact_without_noise():
    R0, t0 = _camera(-15)
    R1, t1 = _camera(20)
    X = _points(10, seed=4)
    P0 = K @ np.hstack([R0, t0[:, None]])
    P1 = K @ np.hstack([R1, t1[:, None]])
    Xr = sv._triangulate_dlt_pair(P0, _project(R0, t0, X), P1, _project(R1, t1, X))
    np.testing.assert_allclose(Xr, X, atol=1e-6)


@pytest.mark.parametrize(
    ("f", "cx", "sane"),
    [(1500.0, 640.0, True), (100.0, 640.0, False), (1e6, 640.0, False), (1500.0, 10.0, False)],
)
def test_intrinsics_sanity_check(f, cx, sane):
    Kc = np.array([[f, 0, cx], [0, f, 512.0], [0, 0, 1]])
    assert sv._is_sane_intrinsics([K, Kc], IMX, IMY) is sane


# ---------------------------------------------------------------- cold start, pinhole stage


def test_svoboda_calibrate_reprojects_a_noise_free_point_cloud():
    cams = [_camera(a, p) for a, p in ((-30, 5), (-10, -5), (10, 5), (30, -5))]
    X = _points(150, seed=5)
    obs = np.stack([_project(R, t, X) for R, t in cams], axis=1)
    obs[np.random.default_rng(6).random(obs.shape[:2]) < 0.1] = np.nan  # some points missing in some cameras
    res = sv.svoboda_calibrate(obs, imx=IMX, imy=IMY, pix_x=0.01, nominal_f_px=1500.0)
    assert res.reproj_rms_px < 0.5
    assert len(res.cals) == 4 and res.xyz.shape == (len(X), 3)
    for c in range(4):
        P = res.K_px[c] @ np.hstack([res.R[c], res.t[c][:, None]])
        uv = np.c_[res.xyz, np.ones(len(X))] @ P.T
        miss = np.linalg.norm(uv[:, :2] / uv[:, 2:3] - obs[:, c], axis=1)
        assert np.nanmedian(miss) < 0.5
    # the reconstruction is the true cloud up to a similarity (no scale without a known length)
    ok = np.isfinite(res.xyz).all(axis=1)
    s_, R_, t_ = sv._umeyama_align(res.xyz[ok], X[ok])
    shape_err = np.linalg.norm(s_ * res.xyz[ok] @ R_.T + t_ - X[ok], axis=1)
    assert np.median(shape_err) < 0.5  # mm, in a cloud 160 mm wide


# ---------------------------------------------------------------- sparse tracks and wand frames


def test_filter_bright_blobs_keeps_large_bright_ones():
    dets = [[[(10.0, 10.0, 8, 500), (20.0, 20.0, 3, 900), (30.0, 30.0, 9, 100)]]]
    assert st.filter_bright_blobs(dets, min_sumg=200, min_n_px=6) == [[[(10.0, 10.0)]]]


def test_2d_tracking_follows_two_particles_and_drops_short_tracks():
    frames = []
    for f in range(12):
        pts = [(100.0 + 5 * f, 100.0 + 2 * f), (600.0 - 4 * f, 300.0 + 3 * f)]
        if f < 3:
            pts.append((900.0, 900.0 + 50 * f))  # appears for 3 frames only
        frames.append([pts])
    tracks = st.track_2d_per_camera(frames, max_step_px=25.0, min_len=8)[0]
    assert len(tracks) == 2
    for tr in tracks:
        np.testing.assert_array_equal(tr.frames, np.arange(12))
        steps = np.linalg.norm(np.diff(tr.xy, axis=0), axis=1)
        assert steps.max() < 6.0  # never jumps to the other particle


def test_track_descriptor_of_a_straight_track():
    tr = st.Track2D(cam=0, frames=np.arange(20), xy=np.c_[np.arange(20) * 3.0, np.full(20, 50.0)])
    cx, cy, major, minor, angle = st._track_descriptor(tr)
    assert (cx, cy) == pytest.approx((28.5, 50.0))
    assert major > 10 * minor
    assert abs(np.sin(np.radians(angle))) < 1e-6  # along x


def test_wand_frames_need_exactly_two_bright_tips():
    dets = [
        [[(10.0, 0.0, 9, 200), (30.0, 0.0, 9, 200)], [(5.0, 5.0, 9, 200)]],  # camera 2 sees one tip
        [[(10.0, 0.0, 9, 200), (30.0, 0.0, 9, 200), (50.0, 0.0, 9, 10)], [(0.0, 0.0, 9, 90), (0.0, 8.0, 9, 90)]],
    ]
    mid, tips = wd._extract_wand_frames(dets, min_sumg=80)
    np.testing.assert_allclose(mid[0, 0], [20.0, 0.0])
    assert np.isnan(mid[0, 1]).all() and tips[0][1] is None
    np.testing.assert_allclose(mid[1, 0], [20.0, 0.0])  # the dim third blob is ignored
    np.testing.assert_allclose(mid[1, 1], [0.0, 4.0])
