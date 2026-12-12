"""The synthetic dumbbell: an independent length check in the measurement volume."""

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest

from openptv2.vsc import benchmark as b
from openptv2.vsc import dumbbell

pytestmark = pytest.mark.unit


SPLITTER = Path(__file__).resolve().parents[2] / "test_data" / "test_splitter" / "parameters_Run1.yaml"


@pytest.fixture(scope="module")
def setup():
    """A one-sided four-camera rig (the lab's wp2-like optics, window perpendicular to z, fluid index 1.41)."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return b.experiment_setup(SPLITTER, [-12, 60, -11, 65, -20, 20], noise_px=0.15)


def _analyse(setup, truth, n=200, seed=0, length=20.0):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        poses = dumbbell.make_poses(setup, truth, length, n, seed)
        return poses, dumbbell.analyse(poses, setup.rig.cals, setup.rig.cpar, setup.vpar)


def test_the_poses_are_a_rigid_pair_of_the_right_length(setup):
    poses, _ = _analyse(setup, setup.rig)
    assert poses.obs_px.shape[1:3] == (2, len(setup.rig.cals)) and len(poses.obs_px) >= 150
    assert np.allclose(np.linalg.norm(poses.xyz[:, 1] - poses.xyz[:, 0], axis=1), 20.0)
    u = (poses.xyz[:, 1] - poses.xyz[:, 0]) / 20.0
    assert abs(u[:, 2].mean()) < 0.15 and 0.2 < (u[:, 2] ** 2).mean() < 0.5  # orientations spread over the sphere
    assert ((poses.xyz >= setup.box[:, 0]) & (poses.xyz <= setup.box[:, 1])).all()


def test_exact_cameras_show_no_length_error(setup):
    _, r = _analyse(setup, setup.rig)
    assert r.sigmas < 3 and abs(r.mean_error) < 0.002
    assert "no length error" in r.text()


def test_a_pure_shift_of_the_volume_is_not_seen(setup):
    """A camera drift moves the volume nearly rigidly; no length, and no velocity, changes."""
    case = b.make_case(setup, "drift", 0.5)
    _, r = _analyse(setup, case.truth)
    assert r.sigmas < 3


def test_a_wrong_fluid_index_is_a_depth_stretch_the_dumbbell_sees(setup):
    base = setup.rig
    _, r = _analyse(setup, base.with_(n_water=base.n_water * 1.02))
    assert r.sigmas > 10
    assert abs(r.across) < 0.003  # across the viewing axis nothing
    assert -0.03 < r.along < -0.015  # along it a stretch of about 2 % (the index error)
    assert "the cameras are wrong" in r.text()


def test_a_bowed_window_is_a_scale_error_in_both_directions(setup):
    case = b.make_case(setup, "cylinder", 0.5)
    _, r = _analyse(setup, case.truth)
    assert r.sigmas > 5 and r.across > 0.002 and r.along > r.across  # longer lengths, more along the viewing axis than across


def test_more_poses_and_a_longer_dumbbell_give_a_tighter_scale(setup):
    _, few = _analyse(setup, setup.rig, n=40, length=10.0)
    _, many = _analyse(setup, setup.rig, n=300, length=20.0)
    assert many.along_se < 0.5 * few.along_se and many.across_se < 0.5 * few.across_se


def test_a_real_recording_read_by_selfcal_goes_through_the_same_analysis(setup):
    from openptv2.selfcal import Dumbbell

    poses, r = _analyse(setup, setup.rig)
    again = dumbbell.analyse(Dumbbell(poses.obs_px, poses.length_mm), setup.rig.cals, setup.rig.cpar, setup.vpar)
    assert again == r


def test_a_dumbbell_recording_checks_other_cameras(setup, tmp_path):
    """The command for a real recording: the experiment's own cameras show no length error, cameras that see the
    volume stretched by 1 % along the viewing axis (a wrong fluid index) do."""
    import shutil

    from openptv2.autocalibration import cam_files
    from openptv2.storage import RunStore
    from openptv2.storage.run_store import store_target

    exp = tmp_path / "exp"
    shutil.copytree(SPLITTER.parent, exp, ignore=shutil.ignore_patterns("res", "img"))
    poses, _ = _analyse(setup, setup.rig, n=150)
    store = RunStore(str(store_target(exp / SPLITTER.name)), mode="w")
    for f, pose in enumerate(poses.obs_px):
        for c in range(pose.shape[1]):
            arr = np.zeros((2, 8))
            arr[:, 0] = [0, 1]
            arr[:, 1:3] = pose[:, c]
            arr[:, 3] = 7
            store.write_targets(c, f + 1, arr)
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    stretched = setup.rig.with_(n_water=setup.rig.n_water * 1.02)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from openptv2.vsc.correct import fit_to_anchors

        xyz = b.volume_points(setup, 400, seed=2)
        seen = [(xyz, stretched.project_cam(c, xyz)) for c in range(4)]
        refit = fit_to_anchors(list(setup.rig.cals), setup.rig.cpar, seen)
        for c, cal in enumerate(refit):
            _img, ori, addpar = cam_files(exp, c)
            cal.write(str(wrong / ori.name).encode(), str(wrong / addpar.name).encode())
        text = dumbbell.check_recording(str(exp / SPLITTER.name), 20.0, str(wrong))
    own, other = [line for line in text.splitlines() if line.startswith("| cameras ") and not line.startswith("| cameras |")]
    assert "| no (" in own and "| yes (" in other
