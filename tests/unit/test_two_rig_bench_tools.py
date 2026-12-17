"""The trajectory checks of the two-rig setup (bench/despike.py, bench/track_quality.py, bench/cross_rig_links.py).

They are bench scripts, not library code, but the numbers in docs/plans/2026-12-17-two-rig-best-trajectories.md and in the
final dataset's README come from them, so their logic is pinned here on small synthetic tracks with a known answer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH))

import cross_rig_links  # noqa: E402
import despike  # noqa: E402
import track_quality  # noqa: E402

pytestmark = pytest.mark.unit


def _track(tid, frames, x0, v, curve=0.0):
    """Rows (trajid, time, pos [mm]) of a smooth track: x0 + v t + curve t^2 / 2."""
    t = np.asarray(frames, float) - frames[0]
    pos = np.asarray(x0, float) + np.outer(t, v) + 0.5 * curve * np.outer(t**2, [0.0, 1.0, 0.0])
    return np.full(len(t), tid), np.asarray(frames), pos


def _stack(*tracks):
    return tuple(np.concatenate(c) for c in zip(*tracks))


def _write_store(path: Path, tj, tm, pos):
    root = zarr.open_group(str(path), mode="w")
    g = root.create_group("trajectories")
    g.create_array("trajid", data=np.asarray(tj, np.int64))
    g.create_array("time", data=np.asarray(tm, np.int64))
    g.create_array("pos", data=np.asarray(pos, np.float64))
    return path


# ---------------------------------------------------------------------------- despike


@pytest.mark.parametrize("spike_mm", [10.0, 25.0, 60.0])
def test_despike_puts_a_single_bad_point_back_on_the_track(spike_mm):
    """Only the bad point moves. A large spike also pulls its neighbours' cubics (0.31 of its size one frame away);
    before 2026-12-17 those good neighbours were moved too, by up to 8 mm for a 25 mm spike."""
    rng = np.random.default_rng(0)
    tj, tm, pos = _stack(_track(1, range(40), [0, 0, 0], [10, 2, 0], curve=0.3), _track(2, range(40), [500, 0, 0], [-8, 1, 3]))
    truth = pos.copy()
    pos = pos + rng.normal(0, 0.3, pos.shape)
    pos[20] += [0, 0, spike_mm]  # one badly placed point on track 1
    perm = rng.permutation(len(tj))  # rows in any order; output in the same order
    new, n, sigma = despike.despike(tj[perm], tm[perm], pos[perm])
    back = np.empty_like(new)
    back[perm] = new
    assert n == 1
    assert np.linalg.norm(back[20] - truth[20]) < 2.0
    assert 0.1 < sigma < 1.0
    others = np.ones(len(tj), bool)
    others[20] = False
    np.testing.assert_array_equal(back[others], pos[others])  # nothing else moves


def test_despike_leaves_smooth_tracks_and_short_tracks_alone():
    tj, tm, pos = _stack(_track(1, range(30), [0, 0, 0], [5, 5, 5], curve=0.5), _track(2, range(6), [0, 0, 0], [1, 0, 0]))
    pos[32] += 50.0  # a spike on a 6-point track: too short for 4 + 4 neighbours
    new, n, _ = despike.despike(tj, tm, pos)
    assert n == 0
    np.testing.assert_array_equal(new, pos)


def test_despike_needs_consecutive_frames_around_a_point():
    tj, tm, pos = _track(1, list(range(10)) + list(range(13, 23)), [0, 0, 0], [3, 0, 0])
    pos[9] += 40.0  # next to a 3-frame gap: no 4 neighbours on both sides without a gap
    _, n, _ = despike.despike(tj, tm, pos)
    assert n == 0


# ---------------------------------------------------------------------------- track_quality


def test_second_differences_are_zero_on_a_straight_track_and_skip_gaps():
    tj, tm, pos = _track(1, [0, 1, 2, 3, 5, 6, 7], [0, 0, 0], [4, 0, 0])
    mid, d2, step = track_quality.second_differences(tj, tm, pos)
    np.testing.assert_array_equal(mid, [1, 2, 5])  # the points around the gap 3 -> 5 have no second difference
    np.testing.assert_allclose(d2, 0, atol=1e-12)
    np.testing.assert_allclose(step, 4)


def test_report_counts_jumps_and_clean_long_tracks(tmp_path):
    clean = _track(1, range(60), [0, 0, 0], [10, 0, 0], curve=0.2)
    jumpy = _track(2, range(60), [0, 300, 0], [10, 0, 0])
    jumpy[2][30] += [0, 0, 30.0]  # second difference 30 at the point, 15 at both neighbours
    short = _track(3, range(5), [0, 600, 0], [1, 0, 0])  # below min_len
    store = _write_store(tmp_path / "s.zarr", *_stack(clean, jumpy, short))
    r = track_quality.report(store, jump_mm=10.0, min_len=10)
    assert r["tracks"] == 2 and r["points"] == 120
    assert r["jumps"] == 3 and r["jumpy_tracks"] == 1
    assert r["jumpy_share_of_points"] == pytest.approx(0.5)
    assert r["tracks_ge50"] == 2 and r["points_in_clean_tracks_ge50"] == 60
    assert r["step_p50"] == pytest.approx(10.0, abs=0.5)


def test_positions_in_metres_are_scaled_to_mm():
    assert track_quality.unit_scale(np.array([[0.5, -1.2, 3.0]])) == 1000.0
    assert track_quality.unit_scale(np.array([[500.0, -1200.0, 300.0]])) == 1.0


# ---------------------------------------------------------------------------- cross_rig_links


def _two_bubbles(n=30):
    """Rig B: two bubbles moving side by side, 30 mm apart."""
    return _stack(_track(1, range(n), [0, 0, 0], [10, 0, 0]), _track(2, range(n), [0, 30, 0], [10, 0, 0]))


def _check(tmp_path, a_rows, lag):
    b_store = _write_store(tmp_path / "b.zarr", *_two_bubbles())
    a_store = _write_store(tmp_path / f"a{lag}.zarr", *a_rows)
    b = cross_rig_links.load_b(b_store, near=6.0, first=None, last=None)
    return cross_rig_links.check(a_store, b, near=6.0, far=15.0, first=None, last=None, lag=lag)


def test_links_that_follow_the_other_rig_agree(tmp_path):
    tj, tm, pos = _two_bubbles()
    r = _check(tmp_path, (tj, tm, pos + [1.0, 0.5, 0.0]), lag=1)  # rig A's copy, 1 mm off
    assert r["links"] == 58 and r["testable"] == 58
    assert r["agree"] == 58 and r["switch"] == 0


def test_a_switch_to_the_other_bubble_is_counted(tmp_path):
    tj, tm, pos = _two_bubbles()
    pos = pos + [1.0, 0.5, 0.0]
    # rig A's track 1 jumps to bubble 2 from frame 15 on (and track 2 is lost there)
    a1 = np.r_[pos[:15], pos[30 + 15:]]
    rows = (np.ones(30, int), np.arange(30), a1)
    r = _check(tmp_path, rows, lag=1)
    assert r["switch"] == 1 and r["agree"] == 28


def test_lag_catches_a_wrong_join_across_a_gap(tmp_path):
    tj, tm, pos = _two_bubbles()
    pos = pos + [1.0, 0.5, 0.0]
    # rig A joined bubble 1 (frames 0-11) to bubble 2 (frames 15-29) and filled the 3-frame gap in between,
    # as a stitch does: the filled points lie between the bubbles, near neither
    fill = pos[11] + np.outer(np.arange(1, 4) / 4, pos[30 + 15] - pos[11])
    a1 = np.r_[pos[:12], fill, pos[30 + 15:]]
    rows = (np.ones(30, int), np.arange(30), a1)
    r1 = _check(tmp_path, rows, lag=1)
    assert r1["switch"] == 0  # every one-frame step is short: the wrong join is invisible
    r4 = _check(tmp_path, rows, lag=4)
    # four-frame steps that start on bubble 1 and end on the far side of the fill: 9 -> 13, 10 -> 14, 11 -> 15
    assert r4["switch"] == 3
