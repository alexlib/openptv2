"""Calibration error from image correlation (no matching): a known error of one camera's model is recovered."""

import contextlib
import copy
import io

import numpy as np
import pytest

from openptv2 import rectify
from openptv2.synthetic_rig import cavity_rig
from openptv2.vsc import imagecorr as ic

pytestmark = pytest.mark.unit

SHAPE = (256, 320)
Z_RANGE = (-8.0, 8.0)


def render(px, sigma=1.0):
    im = np.zeros(SHAPE)
    half = int(4 * sigma) + 1
    for x, y in px:
        if not (np.isfinite(x) and -5 < x < SHAPE[1] + 5 and -5 < y < SHAPE[0] + 5):
            continue
        r0, c0 = int(y - 0.5), int(x - 0.5)
        rr, cc = np.mgrid[max(r0 - half, 0) : min(r0 + half + 1, SHAPE[0]), max(c0 - half, 0) : min(c0 + half + 1, SHAPE[1])]
        im[rr, cc] += 200 * np.exp(-((cc + 0.5 - x) ** 2 + (rr + 0.5 - y) ** 2) / (2 * sigma**2))
    return im


@pytest.fixture(scope="module")
def scene():
    with contextlib.redirect_stdout(io.StringIO()):
        rig = cavity_rig(imx=SHAPE[1], imy=SHAPE[0])
    rng = np.random.default_rng(1)
    pts = [rng.uniform([-14, -12, -8], [14, 12, 8], (1500, 3)) for _ in range(15)]
    ims_a = [render(rig.project_cam(0, p)) for p in pts]
    ims_b = [render(rig.project_cam(1, p)) for p in pts]
    return rig, np.concatenate(pts), ims_a, ims_b


def predicted(rig, cal_b, pts, centres, half=16):
    """Median signed offset of the true blobs from their partners' epipolar lines under ``cal_b``, per window."""
    pa, pb = rig.project_cam(0, pts), rig.project_cam(1, pts)
    _, signed, _, _ = rectify.epipolar_offsets(pa, pb, rig.cals[0], cal_b, rig.cpar, Z_RANGE)
    out = np.full(len(centres), np.nan)
    for w, (x, y) in enumerate(centres):
        inside = (np.abs(pa[:, 0] - x) < half) & (np.abs(pa[:, 1] - y) < half) & np.isfinite(signed)
        if inside.sum() > 20:
            out[w] = np.median(signed[inside])
    return out


@pytest.mark.parametrize("change", ["none", "shift", "turn"])
def test_a_known_error_of_camera_b_is_recovered_window_by_window(scene, change):
    rig, pts, ims_a, ims_b = scene
    cal_b = copy.deepcopy(rig.cals[1])
    if change == "shift":
        pos = np.array(cal_b.get_pos(), float)
        pos[0] += 0.3
        cal_b.set_pos(pos)
    elif change == "turn":
        ang = np.array(cal_b.get_angles(), float)
        ang[0] += 0.0002
        cal_b.set_angles(ang)
    res = ic.measure(ims_a, ims_b, rig.cals[0], cal_b, rig.cpar, 0.0, Z_RANGE, size=32, step=16)
    want = predicted(rig, cal_b, pts, res.centres)
    good = np.isfinite(res.offset) & np.isfinite(want) & (res.coverage > 0.9) & (res.strength >= 10)
    assert good.sum() >= 30
    err = res.offset[good] - want[good]
    assert abs(np.median(err)) < 0.04, np.median(err)
    assert np.percentile(np.abs(err), 90) < 0.25
    if change != "none":
        assert abs(np.median(want[good])) > 0.15  # the error is real, not lost in the noise


def test_band_offset_reads_the_sideways_position_of_a_band():
    """A band along x, 1.5 px down (y): camera B's particles sit 1.5 px on the normal side, so A's blobs are -1.5 px."""
    size = 32
    lags = np.arange(-(size - 1), size)
    corr = (np.exp(-((lags[:, None] - 1.5) ** 2) / 2.0) * np.ones(2 * size - 1)[None])[None]
    off, strength, _, _ = ic.band_offset(corr, np.array([[1.0, 0.0]]), half_length=10)
    assert off[0] == pytest.approx(-1.5, abs=0.02)
    assert strength[0] > 5


def test_the_joint_fit_takes_observations_seen_by_two_cameras_only(scene):
    """Pair observations (the other cameras NaN), as image correlation gives them: the fit uses them and the cameras
    come to agree again."""
    from openptv2.vsc.correct import correct_jointly
    from openptv2.vsc.select import CANDIDATES

    rig, pts, _, _ = scene
    rng = np.random.default_rng(5)
    off = [copy.deepcopy(c) for c in rig.cals]
    for c in off:
        c.set_angles(np.array(c.get_angles(), float) + rng.normal(0, 0.00012, 3))
    sample = pts[rng.permutation(len(pts))[:1500]]
    full = np.stack([rig.project_cam(c, sample) for c in range(4)], axis=1)
    pairs = np.full_like(full, np.nan)
    for k, (a, b) in enumerate([(a, b) for a in range(4) for b in range(a + 1, 4)]):
        rows = np.arange(k, len(full), 6)
        pairs[rows, a], pairs[rows, b] = full[rows, a], full[rows, b]
    keep = np.isfinite(pairs[..., 0]).sum(axis=1) == 2
    grid = np.array([[x, y, z] for x in (-6.0, 0.0, 6.0) for y in (-6.0, 0.0, 6.0) for z in (-4.0, 4.0)])
    anchors = [(grid, rig.project_cam(c, grid)) for c in range(4)]

    def worst_pair(cals):
        seen = np.isfinite(full[..., 0]).all(axis=1)
        out = []
        for a in range(4):
            for b in range(a + 1, 4):
                _, s, _, _ = rectify.epipolar_offsets(full[seen, a], full[seen, b], cals[a], cals[b], rig.cpar, Z_RANGE)
                out.append(np.median(np.abs(s)))
        return max(out)

    with contextlib.redirect_stdout(io.StringIO()):
        fit = correct_jointly(off, rig.cpar, rig.vpar, pairs[keep], anchors=anchors, free=CANDIDATES["exterior"])
    assert fit.n_points > 1000
    assert worst_pair(off) > 0.3
    assert worst_pair(fit.cals) < 0.05
