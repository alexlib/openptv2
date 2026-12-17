"""Where the camera correction and the measured band apply, and where they say they do not (docs/vsc-applicability.md).
The truth is known: a rig built from the synthetic cavity cameras."""

import contextlib
import io
import warnings

import numpy as np
import pytest

from openptv2.storage import RunStore
from openptv2.vsc import benchmark as bench
from openptv2.vsc import run, select
from openptv2.vsc.anchors import MIN_DEPTH_RATIO, Anchors
from openptv2.vsc.autoband import WIDEST_PX, measure_band
from openptv2.vsc.correct import correct, correct_jointly
from openptv2.vsc.heldout import Setting
from openptv2.vsc.leftover import LIMIT_PX, systematic_residual


@contextlib.contextmanager
def quiet():
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        yield


@pytest.fixture(scope="module")
def setup():
    with quiet():
        return bench.cavity_setup(particles=600, frames=8, noise_px=0.15)


def block(setup, rig, z_levels, n=80, seed=4):
    rng = np.random.default_rng(seed)
    z = np.resize(np.asarray(z_levels, float), n)
    xyz = np.column_stack([rng.uniform(-25, 25, n), rng.uniform(-25, 25, n), z])
    with quiet():
        obs = rig.observe(xyz, 0.2, rng)
    keep = np.isfinite(obs[..., 0]).sum(axis=1) >= 3
    return Anchors(xyz[keep], obs[keep])


def recording(setup, truth, cals, path):
    """A store of detections of ``truth``, matched with ``cals`` at the 2 px band."""
    pitch = float(setup.rig.cpar.pix_x)
    keep = float(setup.vpar.eps0)
    with quiet():
        positions = bench.record(setup, truth, path)
        setup.vpar.eps0 = 2.0 * pitch
        bench.match(setup, cals, path, positions)
    setup.vpar.eps0 = keep
    return Setting(RunStore(str(path), mode="r"), setup.rig.cpar, setup.vpar, cals, {}), sorted(positions)


def test_a_flat_block_is_not_used(setup):
    deep, flat = block(setup, setup.rig, [-20, 0, 20]), block(setup, setup.rig, [0])
    assert deep.depth_ratio() > MIN_DEPTH_RATIO > flat.depth_ratio()
    assert run.usable_block(deep, 0.05)[0] is deep
    used, lines = run.usable_block(flat, 0.05)
    assert used is None and "too flat" in lines[0]
    assert run.usable_block(None, 0.05)[0] is None
    few = block(setup, setup.rig, [-20, 0, 20], n=20)
    assert run.usable_block(few, 0.05)[0] is few and "weak" in run.usable_block(few, 0.05)[1][-1]


def test_a_block_with_no_weight_is_refused(setup):
    with pytest.raises(ValueError, match="floats away"):
        correct_jointly(setup.rig.cals, setup.rig.cpar, setup.vpar, np.zeros((10, 4, 2)),
                        anchors=block(setup, setup.rig, [-20, 20]).per_camera(), anchor_share=0.0)


def test_cameras_that_moved_after_the_block_are_corrected(setup, tmp_path):
    """The block images are of the cameras before they moved, so the right correction fits them worse. It must not be
    refused for that (it was, until 2026-12-08)."""
    with quiet():
        moved = bench.make_case(setup, "drift", 1.0).model
    truth = setup.rig.with_(cals=moved)
    files = list(setup.rig.cals)
    anchors = block(setup, setup.rig, [-20, 0, 20])
    s, frames = recording(setup, truth, files, tmp_path / "r.zarr")
    with quiet():
        points = run.fit_points_of(s, frames, anchors, 0.05)
        choice = select.choose_model(s.store, frames, files, s.cpar, s.vpar, folds=2, anchors=anchors, points=points)
        new = select.corrected(choice, s.store, frames, files, s.cpar, s.vpar, anchors=anchors, points=points)
        before, after = bench.geometry(truth, files, setup, n=600), bench.geometry(truth, new, setup, n=600)
    assert choice.name != select.NONE and not choice.blocked(choice.name)
    assert before.disparity_px > 0.6 and after.disparity_px < 0.1
    assert after.err3d_um < before.err3d_um
    i = choice.bands.index(1.0)
    assert choice.matches[choice.name][i] > 3 * choice.matches[select.NONE][i]


def test_cameras_too_far_off_are_said_to_be(setup, tmp_path):
    with quiet():
        far = bench.make_case(setup, "drift", 15.0).model
    s, frames = recording(setup, setup.rig, far, tmp_path / "r.zarr")
    with quiet(), pytest.raises(ValueError, match="calibrate again"):
        run.fit_points_of(s, frames, None, 0.05)


@pytest.mark.parametrize("kind, size, described", [("drift", 1.0, True), ("wedge", 0.5, True), ("warp", 0.5, False),
                                                   ("cylinder", 2.0, False)])
def test_the_leftover_pattern_tells_what_the_cameras_cannot_describe(setup, kind, size, described):
    with quiet():
        case = bench.make_case(setup, kind, size)
        tracers = case.truth.observe(bench.volume_points(setup, 4000, seed=9), 0.15, np.random.default_rng(9))
        tracers = tracers[np.isfinite(tracers).all(axis=(1, 2))]
        anchors = block(setup, case.truth, [-20, 0, 20])
        new = correct(case.model, setup.rig.cpar, setup.vpar, tracers, anchors=anchors.per_camera()).cals
        value = systematic_residual(tracers, new, setup.rig.cpar, setup.vpar)
    assert (value < LIMIT_PX) == described, value


def test_the_band_is_not_offered_where_it_would_let_ghosts_in(setup, tmp_path):
    s, frames = recording(setup, setup.rig, list(setup.rig.cals), tmp_path / "good.zarr")
    with quiet():
        lines, band = run.matching_band(s, s.cals, None, frames)
    assert band is not None and band < WIDEST_PX and "Set criteria.eps0" in lines[1]
    with quiet():
        moved = bench.make_case(setup, "drift", 1.0).model
        lines, band = run.matching_band(s, moved, None, frames)
    assert band is None and ("Do not set" in lines[-1] or "Not measured" in lines[-1])


def test_the_band_needs_three_cameras(setup):
    with pytest.raises(ValueError, match="two cameras"):
        measure_band(None, [], setup.rig.cals[:2], setup.rig.cpar, setup.vpar)


def test_no_band_is_offered_when_the_errors_have_a_long_tail(setup, tmp_path):
    """Most blobs exact, some far off (as in the synthetic case 352): the median says nothing about the tail, so the
    band from it would lose true matches; the report keeps the band in use."""
    from openptv2.vsc import autoband

    keep = setup.noise_px
    setup.noise_px = 0.02
    try:
        s, frames = recording(setup, setup.rig, list(setup.rig.cals), tmp_path / "tail.zarr")
    finally:
        setup.noise_px = keep
    rng = np.random.default_rng(0)
    pitch = float(s.cpar.pix_x)
    writable = RunStore(str(tmp_path / "tail.zarr"))
    for f in frames:  # 15 % of the blobs moved by 0.4 px: a long tail
        for c in range(4):
            key = f"targets/cam_{c}/frame_{f:06d}"
            arr = np.asarray(writable.root[key])
            far = rng.random(len(arr)) < 0.15
            arr[far, 1:3] += rng.normal(0, 0.4, (int(far.sum()), 2))
            writable.root[key][:] = arr
    s = Setting(RunStore(str(tmp_path / "tail.zarr"), mode="r"), s.cpar, s.vpar, s.cals, {})
    s.vpar.eps0 = 1.5 * pitch
    with quiet():
        tail = autoband.tail_ratio(s.store, frames, s.cals, s.cpar, s.vpar)
        lines, band = run.matching_band(s, s.cals, None, frames)
    assert tail > autoband.MAX_TAIL and band is None and "long tail" in lines[-1]
