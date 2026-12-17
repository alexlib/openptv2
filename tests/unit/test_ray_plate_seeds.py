"""Ray-based plate pose seeds and gate 1 scoring (plate_multiplane Step 2).

Plan: docs/plans/archive/2026-12-12-ray-residuals-and-ray-based-plate-seeds-plan.md.
On the synthetic cavity rig (glass + water, known truth), pinhole PnP
gate 1 falsely rejects a correctly labelled view (1.10 px > 1 px gate) and
seeds plate poses ~1-3 mm / ~1-2 deg off; the exact-ray path keeps the view
and seeds the plate poses essentially exactly.  Without seed calibrations
(or with all-air multimedia) the pinhole path must be unchanged.
"""

import copy

import numpy as np
import pytest

from openptv2.algorithms.parameters import MmNp
from openptv2.plate_bundle import rodrigues
from openptv2.plate_multiplane import (
    PlateGrid,
    pinhole_K,
    prepare_bundle,
    ray_plate_pose,
)
from openptv2.synthetic_rig import cavity_rig

pytestmark = pytest.mark.unit

GRID = PlateGrid(nx=6, ny=7, pitch_x=10.0, pitch_y=10.0, datum_ix=2, datum_iy=3)


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


POSES = {
    "00": (np.eye(3), np.zeros(3)),
    "01": (_rot("y", 15) @ _rot("x", 3), np.array([10.0, -10.0, 5.0])),
    "02": (_rot("y", -12) @ _rot("x", -2), np.array([-12.0, 8.0, -8.0])),
    "03": (_rot("y", 8) @ _rot("x", 2), np.array([5.0, 12.0, 10.0])),
}


@pytest.fixture(scope="module")
def rig():
    return cavity_rig()


@pytest.fixture(scope="module")
def data(rig):
    cpar = rig.model_cpar()
    K = pinhole_K(rig.cals[0].int_par.cc, cpar.pix_x, cpar.imx, cpar.imy)
    ids = np.arange(1, GRID.n_points + 1)
    obj = GRID.object_points(ids)
    views = {}
    for fr, (R, t) in POSES.items():
        px = rig.project(obj @ R.T + t)
        for ci in range(len(rig.cals)):
            ok = np.isfinite(px[:, ci, 0])
            views[(ci, fr)] = (ids[ok], px[ok, ci])
    return views, K, cpar


def _rot_err_deg(R_est, R_true):
    c = np.clip((np.trace(R_est @ R_true.T) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def test_ray_plate_pose_recovers_rigid_transform_without_scaling():
    obj = GRID.object_points(np.arange(1, GRID.n_points + 1))
    R_true = _rot("y", 20) @ _rot("x", -4)
    t_true = np.array([7.0, -3.0, 11.0])
    B = obj @ R_true.T + t_true
    R, t, rms = ray_plate_pose(obj, B)
    assert np.allclose(R, R_true, atol=1e-12)
    assert np.allclose(t, t_true, atol=1e-12)
    assert rms < 1e-12
    # no scaling: a 1% stretched copy cannot be fitted away
    _, _, rms_scaled = ray_plate_pose(obj, 1.01 * B)
    assert rms_scaled > 0.05


def test_ray_gate_keeps_view_pinhole_rejects_and_seeds_exactly(rig, data):
    pytest.importorskip("cv2")
    views, K, cpar = data

    pnp = prepare_bundle(views, GRID, K, 4, "00")
    # the status quo: camera 1 on frame 01 is correctly labelled but its
    # pinhole residual (1.10 px) exceeds the 1 px gate through glass/water
    assert pnp.n_pnp == 15
    assert (1, "01") not in pnp.poses

    ray = prepare_bundle(views, GRID, K, 4, "00", seed_cals=rig.cals, cpar=cpar)
    assert ray.n_pnp == 16
    assert (1, "01") in ray.poses
    assert ray.frames == ["00", "01", "02", "03"]
    assert ray.tilt_rejects == [] and ray.dropped == []
    # plate seeds (reference frame is the gauge, truth frame 00 is identity)
    for k, fr in enumerate(ray.free):
        R_true, t_true = POSES[fr]
        assert _rot_err_deg(rodrigues(ray.plate_rvec0[k]), R_true) < 0.01
        assert np.linalg.norm(ray.plate_tvec0[k] - t_true) < 0.01


def test_ray_gate_rejects_swapped_labels_without_losing_good_views(rig, data):
    pytest.importorskip("cv2")
    views, K, cpar = data
    bad = dict(views)
    ids, px = bad[(0, "01")]
    swapped = ids.copy()
    swapped[[0, 7]] = swapped[[7, 0]]
    bad[(0, "01")] = (swapped, px)

    ray = prepare_bundle(bad, GRID, K, 4, "00", seed_cals=rig.cals, cpar=cpar)
    assert ray.n_pnp == 15  # only the mislabelled view fails gate 1
    assert (0, "01") not in ray.poses
    assert {(1, "01"), (2, "01"), (3, "01")} <= set(ray.poses)
    assert "01" in ray.frames


def test_single_camera_frame_is_scored_but_not_kept(rig, data):
    pytest.importorskip("cv2")
    views, K, cpar = data
    extended = dict(views)
    extended[(2, "04")] = views[(2, "03")]  # one camera only, correct labels

    ray = prepare_bundle(extended, GRID, K, 4, "00", seed_cals=rig.cals, cpar=cpar)
    assert ray.n_pnp == 17  # gate 1 passes the single-camera view (ray-refitted)
    assert "04" not in ray.frames  # gate 3 still needs >= 2 cameras
    assert all(fr != "04" for _, fr in ray.poses)


def test_air_multimedia_falls_back_to_the_pinhole_path(rig, data):
    pytest.importorskip("cv2")
    views, K, cpar = data
    air = copy.copy(cpar)
    air.mm = MmNp(1, 1.0, [1.0], [0.0, 0.0, 0.0], 1.0)

    pnp = prepare_bundle(views, GRID, K, 4, "00")
    seeded = prepare_bundle(views, GRID, K, 4, "00", seed_cals=rig.cals, cpar=air)
    assert seeded.frames == pnp.frames and seeded.free == pnp.free
    assert seeded.n_pnp == pnp.n_pnp and seeded.tilt_rejects == pnp.tilt_rejects
    assert seeded.dropped == pnp.dropped
    assert set(seeded.poses) == set(pnp.poses)
    np.testing.assert_allclose(seeded.cam_rvec0, pnp.cam_rvec0)
    np.testing.assert_allclose(seeded.cam_tvec0, pnp.cam_tvec0)
    np.testing.assert_allclose(seeded.plate_rvec0, pnp.plate_rvec0)
    np.testing.assert_allclose(seeded.plate_tvec0, pnp.plate_tvec0)


def test_seed_cals_and_cpar_must_be_given_together(rig, data):
    views, K, cpar = data
    with pytest.raises(ValueError, match="given together"):
        prepare_bundle(views, GRID, K, 4, "00", seed_cals=rig.cals)
    with pytest.raises(ValueError, match="seed_cals has 3"):
        prepare_bundle(views, GRID, K, 4, "00", seed_cals=rig.cals[:3], cpar=cpar)
