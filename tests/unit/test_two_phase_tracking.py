"""Unit tests for the stateful two-phase tracker (velocity + gaps).

Pure array-level tests: no work dir, no calibration (identity project_fn).
"""

import numpy as np

from openptv2.plugins.two_phase_tracking import (
    Tracking,
    TwoPhaseTracker,
    TwoPhaseTrackerConfig,
    _links_to_linkage,
    _match_two_phase_frame,
)


def ident(P):
    """Fake projection: leaves == 3D coords (first 2 dims used as pixels)."""
    P = np.asarray(P, dtype=np.float64)
    return P[:, :2]


def cfg(**kw):
    base = {
        "v_max": 5.0,
        "leaf_weight": 1.0,
        "use_velocity": True,
        "cost_mode": "projected",
        "max_gap": 2,
    }
    base.update(kw)
    return TwoPhaseTrackerConfig(**base)


def leaves_of(frames):
    return [ident(P) for P in frames]


def test_crossing_needs_velocity():
    """Head-on X-cross: raw bounces (swap), velocity crosses (truth)."""
    frames = [
        np.array([[0.0, 0, 0], [2.0, 0, 0]]),
        np.array([[0.9, 0, 0], [1.1, 0, 0]]),  # near-coincident mid-frame
        np.array([[2.0, 0, 0], [0.0, 0, 0]]),
    ]
    raw = TwoPhaseTracker(cfg(use_velocity=False))
    got = raw.track_frames(frames, leaves_of(frames), project_fn=ident)
    # bounce: row0 -> row1 and row1 -> row0 at the crossing step
    assert (1, 0, 2, 1) in got and (1, 1, 2, 0) in got

    vel = TwoPhaseTracker(cfg())
    got = vel.track_frames(frames, leaves_of(frames), project_fn=ident)
    assert (1, 0, 2, 0) in got and (1, 1, 2, 1) in got


def test_gap_bridging():
    """A particle missing one frame is re-caught (max_gap=2)."""
    frames = [
        np.array([[0.0, 0, 0], [9.0, 9, 9]]),
        np.array([[1.0, 0, 0], [9.0, 9, 9]]),
        np.array([[9.0, 9, 9]]),  # pid0 occluded
        np.array([[3.0, 0, 0], [9.0, 9, 9]]),
    ]
    tr = TwoPhaseTracker(cfg())
    got = tr.track_frames(frames, leaves_of(frames), project_fn=ident)
    # gap-spanning link (1,0) -> (3,0): last seen row 0 to row 0
    assert (1, 0, 3, 0) in got


def test_gap_retires():
    """A particle missing longer than max_gap is not re-caught."""
    frames = [
        np.array([[0.0, 0, 0]]),
        np.array([[9.0, 9, 9]]),
        np.array([[9.0, 9, 9]]),
        np.array([[9.0, 9, 9]]),
        np.array([[4.0, 0, 0]]),
    ]
    tr = TwoPhaseTracker(cfg(max_gap=2))
    got = tr.track_frames(frames, leaves_of(frames), project_fn=ident)
    assert all(t1 != 4 for _, _, t1, _ in got)  # never re-caught


def test_cold_start_zero_velocity():
    """First link from standstill links nearest neighbour."""
    frames = [np.array([[0.0, 0, 0]]), np.array([[0.4, 0, 0]])]
    tr = TwoPhaseTracker(cfg())
    assert tr.track_frames(frames, leaves_of(frames), project_fn=ident) == [
        (0, 0, 1, 0)
    ]


def test_cost_3d_without_project_fn():
    """No project_fn -> 3D costs, velocity still crosses."""
    frames = [
        np.array([[0.0, 0, 0], [2.0, 0, 0]]),
        np.array([[0.9, 0, 0], [1.1, 0, 0]]),
        np.array([[2.0, 0, 0], [0.0, 0, 0]]),
    ]
    tr = TwoPhaseTracker(cfg(cost_mode="3d"))
    got = tr.track_frames(frames, leaves_of(frames), project_fn=None)
    assert (1, 0, 2, 0) in got and (1, 1, 2, 1) in got


def test_cascade_merge_additive():
    """Merge extends free ends, never steals, accepts gap links."""
    import importlib.util
    from pathlib import Path as _Path

    spec = importlib.util.spec_from_file_location(
        "cascade_track",
        _Path(__file__).resolve().parent.parent.parent / "scripts" / "cascade_track.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    merge_links = mod.merge_links
    corr_prev = [[-1, -1], [0, -1]]  # frame1: row0<-row0, row1 head
    corr_next = [[0, -2], [-1, -1]]  # row0->row0; row1 tail (-2 = dropped)
    nrows = [2, 2]
    # (0,1)->(1,1): both ends free -> accepted (extends tail+head)
    # (0,0)->(1,1): target taken after first -> rejected (no steal)
    # (0,1)->(1,0): source free but target taken by base -> rejected
    # gap link (0,1)->(1,1) counted once
    tp_links = [(0, 1, 1, 1), (0, 0, 1, 1), (0, 1, 1, 0)]
    mp, mn, n, added = merge_links(corr_prev, corr_next, tp_links, nrows)
    assert n == 1 and added == [(0, 1, 1, 1)]
    assert list(mn[0]) == [0, 1] and list(mp[1]) == [0, 1]
    # base links untouched
    assert mn[0][0] == 0 and mp[1][0] == 0


def test_bidirectional_tracking():
    """Bidirectional tracking resolves crossings and returns clean 1-to-1 chains."""
    frames = [
        np.array([[0.0, 0, 0], [2.0, 0, 0]]),
        np.array([[0.9, 0, 0], [1.1, 0, 0]]),
        np.array([[2.0, 0, 0], [0.0, 0, 0]]),
    ]
    tr = TwoPhaseTracker(cfg(bidirectional=True))
    got = tr.track_frames(frames, leaves_of(frames), project_fn=ident)
    assert (1, 0, 2, 0) in got and (1, 1, 2, 1) in got

    # Test return_chains=True with bidirectional=True
    links, chains = tr.track_frames(
        frames, leaves_of(frames), project_fn=ident, return_chains=True
    )
    assert len(links) == len(got)
    assert len(chains) == 2
    assert all(len(c["frames"]) == 3 for c in chains)


def test_linkage_drops_gap_links_no_phantom():
    """Gap links never reach ptv_is: two of them with coinciding rows made a
    reciprocal phantom link (964:1161->966:1191 + 965:1161->967:1191 wrote
    965:1161 <-> 966:1191, an 82 mm one-frame step on a real 4-camera run)."""
    frames = [964, 965, 966, 967]
    sizes = [2, 2, 2, 2]
    links = [(0, 1, 2, 1), (1, 1, 3, 1), (0, 0, 1, 0)]  # two gaps + one real link
    lk = _links_to_linkage(links, frames, sizes)
    (p964, n964), (p965, n965), (p966, n966), (p967, n967) = lk
    assert n964.tolist() == [0, -1] and p965.tolist() == [0, -1]  # consecutive kept
    assert n965[1] == -1 and p966[1] == -1  # no phantom 965:1 <-> 966:1
    assert p967[1] == -1 and n964[1] == -1  # gap ends left unlinked


def test_linkage_skips_missing_frame_numbers():
    """Consecutive list positions but non-consecutive frame numbers = a gap."""
    lk = _links_to_linkage([(0, 0, 1, 0)], [10, 12], [1, 1])
    assert lk[0][1][0] == -1 and lk[1][0][0] == -1


def test_project_fn_batched_matches_pointwise():
    """Bug 3 (plan step 2): batched project_fn == old point-by-point loop."""
    from types import SimpleNamespace

    from openptv2.algorithms.calibration import Calibration
    from openptv2.algorithms.imgcoord import img_coord_batch
    from openptv2.algorithms.parameters import ControlPar

    base = (
        __import__("pathlib").Path(__file__).resolve().parent.parent.parent
        / "test_data"
        / "test_cavity"
    )
    cals = [
        Calibration.from_file(
            str(base / f"cal/cam{c}.tif.ori"),
            str(base / f"cal/cam{c}.tif.addpar"),
        )
        for c in (1, 2)
    ]
    cpar = ControlPar()
    cpar.imx, cpar.imy, cpar.pix_x, cpar.pix_y = 1280, 1024, 0.012, 0.012
    fn = Tracking(
        ptv=None, exp=SimpleNamespace(cals=cals, cpar=cpar)
    )._build_project_fn()
    assert fn is not None
    rng = np.random.default_rng(1)
    pts = rng.uniform([-60, -30, -20], [50, 50, 20], size=(25, 3))
    got = fn(pts)
    want = np.full_like(got, np.nan)
    for i in range(len(pts)):
        for ci in range(2):
            m = img_coord_batch(pts[i : i + 1], cals[ci], cpar.mm)[0]
            want[i, 2 * ci] = m[0] / 0.012 + 640.0
            want[i, 2 * ci + 1] = 512.0 - m[1] / 0.012
    np.testing.assert_allclose(got, np.nan_to_num(want), rtol=1e-12, atol=1e-12)
    assert fn(np.zeros((0, 3))).shape == (0, 4)


def test_missing_camera_not_penalized():
    """Bug 2 (plan step 3): a 3-of-4 candidate must not pay for the 4th cam.

    Candidate row 0 is the true partner, 1 px away in 3 shared cameras,
    missing in cam 4 (stored as pixel 0,0 after nan_to_num). Candidate row 1
    is a 4-camera stranger 5 px away everywhere. The stranger must not win.
    """
    C = 4
    pts0 = np.array([[0.0, 0, 0]])
    pts1 = np.array([[0.5, 0, 0], [0.6, 0, 0]])
    pred_xy = np.tile(np.array([100.0, 100.0]), C).reshape(1, -1)
    row_true = np.array([[101.0, 100.0]] * 3 + [[0.0, 0.0]])
    row_stranger = np.full((C, 2), [105.0, 100.0])
    xy1 = np.vstack([row_true, row_stranger]).reshape(2, -1)
    seen0 = np.ones((1, C), dtype=bool)
    seen1 = np.array([[True, True, True, False], [True] * C])
    got, _ = _match_two_phase_frame(
        pts0,
        pts1,
        pred_xy,
        xy1,
        np.array([0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        5.0,
        1.0,
        cost_mode="projected",
        seen0=seen0,
        seen1=seen1,
    )
    assert got == {(0, 0)}


def _seen_scene():
    """3-frame scene where a 3-of-4 true partner fights a 4-cam stranger."""
    C = 4
    frames = [
        np.array([[0.0, 0, 0]]),
        np.array([[1.0, 0, 0]]),
        np.array([[2.0, 0, 0], [2.0, 0.3, 0]]),
    ]
    full = np.tile([100.0, 100.0], (1, C))
    leaves = [full.copy(), full.copy(), np.zeros((2, 2 * C))]
    leaves[2][0, :] = np.tile([100.5, 100.0], C)  # true partner
    leaves[2][0, 2 * 3 : 2 * 4] = [0.0, 0.0]  # cam 4 missing (nan_to_num'd)
    leaves[2][1, :] = np.tile([101.0, 100.0], C)  # stranger, all cams
    seen = [
        np.ones((1, C), dtype=bool),
        np.ones((1, C), dtype=bool),
        np.array([[True, True, True, False], [True] * C]),
    ]

    def project_fn(P):
        n = len(np.asarray(P))
        return np.tile(np.array([100.0, 100.0]), (n, C))

    return frames, leaves, seen, project_fn


def test_frame_seen_wires_into_track_frames():
    """End-to-end: the seen-mask (as do_tracking builds it via
    RunStore.read_seen) decides the link. Without it the stranger wins."""
    frames, leaves, seen, project_fn = _seen_scene()
    tr = TwoPhaseTracker(TwoPhaseTrackerConfig())
    assert (1, 0, 2, 0) in tr.track_frames(frames, leaves, project_fn, frame_seen=seen)
    tr2 = TwoPhaseTracker(TwoPhaseTrackerConfig())
    assert (1, 0, 2, 1) in tr2.track_frames(frames, leaves, project_fn)


def test_wrong_seen_mask_raises_not_falls_back():
    """A misshaped mask must not silently revert to the NaN check (bug 2)."""
    import pytest

    pts0 = np.zeros((1, 3))
    pts1 = np.array([[0.1, 0, 0]])
    xy = np.zeros((1, 8))
    with pytest.raises(ValueError, match="seen1"):
        _match_two_phase_frame(
            pts0,
            pts1,
            xy,
            xy,
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            5.0,
            1.0,
            cost_mode="projected",
            seen0=np.ones((1, 4), dtype=bool),
            seen1=np.ones((1, 3), dtype=bool),
        )


def test_track_frames_uses_seen_mask_end_to_end():
    """Full tracker path: leaves went through nan_to_num (missing = 0,0), the
    mask says cam 4 is missing for the true partner; the stranger must lose."""
    C = 4
    f0 = np.array([[0.0, 0, 0]])
    f1 = np.array([[0.05, 0, 0], [0.30, 0, 0]])
    leaf0 = np.tile([100.0, 100.0], C).reshape(1, -1)
    leaf1 = np.vstack(
        [
            np.array([[101.0, 100.0]] * 3 + [[0.0, 0.0]]).reshape(1, -1),
            np.full((C, 2), [105.0, 100.0]).reshape(1, -1),
        ]
    )
    seen = [np.ones((1, C), bool), np.array([[1, 1, 1, 0], [1, 1, 1, 1]], bool)]
    cfg = TwoPhaseTrackerConfig(v_max=1.0, use_velocity=False, max_gap=1)
    # projection of the (stationary) prediction = the frame-0 leaf
    links = TwoPhaseTracker(cfg).track_frames(
        [f0, f1],
        [leaf0, leaf1],
        project_fn=lambda p: np.tile(leaf0, (len(p), 1)),
        frame_seen=seen,
    )
    assert (0, 0, 1, 0) in links


def test_resolve_confirm_defaults_and_explicit_values():
    from openptv2.plugins.two_phase_tracking import resolve_confirm

    # absent: on for small v_max, with confirm_ends
    assert resolve_confirm({}, 1.0) == (0.3, True, "")
    assert resolve_confirm({"confirm_ends": False}, 0.86) == (0.3, False, "")
    # absent but large v_max: off, with a note
    tol, ends, note = resolve_confirm({}, 15.5)
    assert tol is None and "confirm_tol" in note
    # explicit number / null always wins; confirm_ends has one default, on
    assert resolve_confirm({"confirm_tol": 0.5}, 1.0) == (0.5, True, "")
    assert resolve_confirm({"confirm_tol": None}, 1.0) == (None, True, "")
    assert resolve_confirm({"confirm_tol": 0.5, "confirm_ends": False}, 1.0) == (0.5, False, "")
    # "auto" is the same as leaving it out
    assert resolve_confirm({"confirm_tol": "auto"}, 1.0) == (0.3, True, "")
    assert resolve_confirm({"confirm_tol": 0.2, "confirm_ends": True}, 20.0) == (
        0.2,
        True,
        "",
    )


def test_blob_gate_removes_candidates_whose_brightness_changed():
    """Brightness continuity: the near candidate is a different (much brighter)
    particle; with the gate the true, similar-brightness partner wins even though
    it is farther away. Without the gate the near stranger is taken."""
    pts0 = np.array([[0.0, 0.0, 0.0]])
    pts1 = np.array([[0.05, 0.0, 0.0], [0.30, 0.0, 0.0]])  # stranger near, partner far
    logb0 = np.log(np.array([[500.0, 500.0, 500.0]]))
    logb1 = np.log(np.array([[2000.0] * 3, [520.0] * 3]))  # stranger 4x brighter
    args = (
        pts0,
        pts1,
        np.zeros((1, 0)),
        np.zeros((2, 0)),
        np.array([0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        1.0,
        0.0,
    )
    plain, _ = _match_two_phase_frame(*args, cost_mode="3d")
    assert plain == {(0, 0)}  # nearest
    gated, _ = _match_two_phase_frame(
        *args, cost_mode="3d", logb0=logb0, logb1=logb1, blob_gate=0.5
    )
    assert gated == {(0, 1)}
    # no common camera -> cannot judge -> candidate stays
    nan1 = np.full((2, 3), np.nan)
    kept, _ = _match_two_phase_frame(
        *args, cost_mode="3d", logb0=logb0, logb1=nan1, blob_gate=0.5
    )
    assert kept == {(0, 0)}


def test_resolve_confirm_auto_defaults_and_overrides():
    from openptv2.plugins.two_phase_tracking import (
        DEFAULT_CONFIRM_AUTO,
        resolve_confirm_auto,
    )

    assert resolve_confirm_auto({}) == DEFAULT_CONFIRM_AUTO
    assert resolve_confirm_auto({"confirm_tol": 0.5}) is None  # explicit wins
    assert resolve_confirm_auto({"confirm_tol": None}) is None
    assert resolve_confirm_auto({"confirm_auto": 5}) == 5.0
    assert resolve_confirm_auto({"confirm_auto": None}) is None
    assert resolve_confirm_auto({"confirm_tol": 0.5, "confirm_auto": 4}) == 4.0


def test_confirm_auto_sets_tolerance_from_the_noise_level():
    """Two tracks with the same shape but 10x the noise: a fixed tolerance would treat
    them differently, the automatic one follows the median kink."""
    from openptv2.tracking_postprocess import median_kink

    rng = np.random.default_rng(0)
    t = np.arange(40)[:, None]
    base = np.hstack([0.05 * t, 0 * t, 0 * t]).astype(float)
    frames_lo = [base[i : i + 1] + rng.normal(0, 0.01, (1, 3)) for i in range(40)]
    frames_hi = [base[i : i + 1] + rng.normal(0, 0.10, (1, 3)) for i in range(40)]
    links = [(i, 0, i + 1, 0) for i in range(39)]
    lo, hi = median_kink(links, frames_lo), median_kink(links, frames_hi)
    assert 7 < hi / lo < 14
    assert np.isnan(median_kink([], frames_lo))


def _noisy_tracks(n_tracks, n_frames, sigma, spacing, seed=0):
    """Straight slow tracks with position noise, on a grid with the given spacing."""
    rng = np.random.default_rng(seed)
    g = int(np.ceil(n_tracks ** (1 / 3)))
    base = (
        np.array(np.meshgrid(*[np.arange(g)] * 3)).reshape(3, -1).T[:n_tracks] * spacing
    ).astype(float)
    v = np.array([0.08, 0.0, 0.0])
    return [base + v * t + rng.normal(0, sigma, base.shape) for t in range(n_frames)]


def test_kink_statistics_measure_noise_density_and_ratio():
    from openptv2.tracking_postprocess import kink_statistics

    frames = _noisy_tracks(200, 12, 0.03, spacing=4.5)
    links = [(t, i, t + 1, i) for t in range(11) for i in range(200)]
    st = kink_statistics(links, frames)
    assert 0.05 < st["median_kink"] < 0.25 and st["median_step"] > 0.05
    assert st["ratio"] == st["median_kink"] / st["median_step"]
    assert st["neighbours"] <= 7  # 4.5 mm grid: few neighbours within 5 mm
    dense = kink_statistics(links, _noisy_tracks(200, 12, 0.03, spacing=1.5))
    assert dense["neighbours"] > st["neighbours"] * 3


def test_confirm_auto_is_guarded_by_density_and_noise_dominated_kink():
    cfg = TwoPhaseTrackerConfig(
        v_max=1.0, cost_mode="3d", max_gap=1, confirm_tol=0.3, confirm_auto=8.0
    )
    # sparse + noisy: the automatic tolerance is used and follows the noise
    sparse = _noisy_tracks(200, 14, 0.04, spacing=4.5)
    tr = TwoPhaseTracker(cfg)
    tr.track_frames(sparse, None)
    assert tr.last_confirm_info["auto"] is True
    assert tr.last_confirm_tol == tr.last_confirm_info["median_kink"] * 8.0
    # dense: the guard falls back to the fixed tolerance
    dense = _noisy_tracks(200, 14, 0.04, spacing=1.2)
    tr2 = TwoPhaseTracker(cfg)
    tr2.track_frames(dense, None)
    assert tr2.last_confirm_info["auto"] is False and tr2.last_confirm_tol == 0.3


def test_parallel_directions_matches_serial():
    rng = np.random.default_rng(1)
    base = rng.uniform(0, 50, (60, 3))
    vel = rng.normal(0, 0.3, (60, 3))
    frames = [base + t * vel + rng.normal(0, 0.02, (60, 3)) for t in range(8)]
    leaves = [ident(f) for f in frames]
    serial = TwoPhaseTracker(cfg(bidirectional=True)).track_frames(
        frames, leaves, ident
    )
    par = TwoPhaseTracker(
        cfg(bidirectional=True, parallel_directions=True)
    ).track_frames(frames, leaves, ident)
    assert sorted(serial) == sorted(par)
    assert len(serial) > 0


def test_track_store_survives_a_frame_without_particles(tmp_path):
    """The default tracker must not crash when one frame has no particles (reshape(0, -1) is ambiguous)."""
    from openptv2.plugins.two_phase_tracking import track_store
    from openptv2.storage import RunStore

    store = RunStore(tmp_path / "run.zarr", mode="w")
    xyz = np.array([[1.0, 1.0, 0.0], [5.0, 5.0, 0.0]])
    for frame, pts in ((1, xyz), (2, xyz[:0]), (3, xyz + 0.1)):
        ids = np.arange(len(pts), dtype=np.int32).reshape(-1, 1).repeat(2, axis=1)
        store.write_correspondences(frame, pts, ids)
        for cam in range(2):
            rows = np.zeros((len(pts), 8))
            rows[:, 0] = np.arange(len(pts))
            rows[:, 1:3] = pts[:, :2]
            store.write_targets(cam, frame, rows)
    track_store(store, [1, 2, 3], {"v_max": 2.0}, None, None)
