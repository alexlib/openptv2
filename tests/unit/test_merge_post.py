"""Track extraction and membership inference for merge-aware refinement (openptv2.merge_post)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openptv2.loco import project_pixels
from openptv2.merge_post import chains_from_linkage, extend_membership
from openptv2.recorrespond import load_parameters

pytestmark = pytest.mark.unit
YAML = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small" / "parameters_Run1.yaml"


def test_chains_follow_links_and_number_every_row():
    prev = {1: np.array([-1, -1]), 2: np.array([0, -1, -1]), 3: np.array([0, 1])}
    nxt = {1: np.array([0, -2]), 2: np.array([0, -2, -2]), 3: np.array([-2, -2])}
    tid = chains_from_linkage(prev, nxt)
    assert tid[1][0] == tid[2][0] == tid[3][0]               # one chain across three frames
    singles = {tid[1][1], tid[2][1], tid[2][2], tid[3][1]}                     # one-sided links: own chains
    assert len(singles) == 4 and tid[1][0] not in singles
    assert all((tid[f] >= 0).all() for f in tid)


def test_chains_bridge_a_gap_where_the_neighbour_reciprocates():
    prev = {1: np.array([-1]), 2: np.array([-1]), 3: np.array([0])}       # row 0 of frame 3 comes from frame 1
    nxt = {1: np.array([0]), 2: np.array([-2]), 3: np.array([-2])}
    tid = chains_from_linkage(prev, nxt)
    assert tid[1][0] == tid[3][0]
    assert tid[2][0] != tid[1][0]


def test_chains_do_not_loop_on_broken_links():
    prev = {1: np.array([-1]), 2: np.array([-1])}
    nxt = {1: np.array([0]), 2: np.array([0])}                           # link to a row that points elsewhere
    tid = chains_from_linkage(prev, nxt)
    assert (tid[1] >= 0).all() and (tid[2] >= 0).all()


@pytest.fixture(scope="module")
def rig():
    cpar, vpar, cals, _ = load_parameters(YAML)
    pts = np.random.default_rng(2).uniform(-8, 8, (40, 3))
    px = np.stack([project_pixels(pts, c, cpar) for c in cals], axis=1)
    return cpar, cals, pts, px


def test_a_point_without_a_view_attaches_to_the_blob_it_falls_on(rig):
    cpar, cals, pts, px = rig
    n = len(pts)
    frame = np.ones(n, int)
    blob = np.tile(np.arange(n)[:, None], (1, 4))
    centre = px.copy()
    sumg = np.full((n, 4), 100.0)
    blob[0, 2] = -1                                           # point 0 has no blob in camera 3 ...
    centre[0, 2] = np.nan
    sumg[0, 2] = np.nan
    cent3 = px[:, 2, :].copy()
    cent3[0] = px[0, 2] + [0.0, 0.0]                          # ... its blob exists but is listed under point 5's number
    cent3 = np.vstack([cent3[1:], px[0, 2] + [0.7, 0.2]])      # a free blob 0.73 px from point 0's projection
    blobs = {(1, c): (px[:, c, :], np.full(n, 100.0)) for c in range(4)}
    blobs[(1, 2)] = (cent3, np.full(n, 100.0))
    b2, c2, s2, n_att = extend_membership(frame, pts, blob, centre, sumg, blobs, cpar, cals, radius=2.0)
    assert n_att >= 1
    assert b2[0, 2] == len(cent3) - 1                         # the free blob next to it
    assert c2[0, 2] == pytest.approx(cent3[-1])
    assert (b2[1:, :] == blob[1:, :]).all() or n_att > 1      # other rows only change if they also lacked a view


def test_no_attachment_beyond_the_radius_or_for_points_with_too_few_cameras(rig):
    cpar, cals, pts, px = rig
    n = len(pts)
    frame = np.ones(n, int)
    blob = np.tile(np.arange(n)[:, None], (1, 4))
    blob[0, 2] = -1
    blob[1, :] = [0, -1, -1, 3]                               # point 1 has only two cameras: not extended
    centre = np.where((blob >= 0)[:, :, None], px, np.nan)
    sumg = np.where(blob >= 0, 100.0, np.nan)
    far = {(1, c): (px[:, c, :] + 50.0, np.full(n, 100.0)) for c in range(4)}    # all blobs 50 px away
    b2, _, _, n_att = extend_membership(frame, pts, blob, centre, sumg, far, cpar, cals, radius=2.0)
    assert n_att == 0 and (b2 == blob).all()
    near = {(1, c): (px[:, c, :], np.full(n, 100.0)) for c in range(4)}
    b3, _, _, n_att3 = extend_membership(frame, pts, blob, centre, sumg, near, cpar, cals, radius=2.0)
    assert b3[1, 1] == -1 and b3[1, 2] == -1                  # two-camera point untouched
    assert b3[0, 2] == 0                                      # three-camera point 0 took the blob under its projection


def _track_with_a_gap(rig, gap_frames=(4,)):
    from openptv2.merge_post import fill_gaps  # noqa: F401

    cpar, cals, pts, px = rig
    p0 = pts[0]
    vel = np.array([0.05, 0.03, 0.0])
    frames = [f for f in range(1, 9) if f not in gap_frames]
    pos = np.array([p0 + vel * f for f in frames])
    blobs = {}
    for f in range(1, 9):
        truth = p0 + vel * f
        for c in range(4):
            blobs[(f, c)] = (project_pixels(truth[None], cals[c], cpar), np.array([100.0]))
    n = len(frames)
    a = {"frame": np.array(frames), "tid": np.zeros(n, int), "pos": pos,
         "blob": np.zeros((n, 4), int), "centre": np.zeros((n, 4, 2)), "sumg": np.full((n, 4), 100.0),
         "blobs": blobs}
    return cpar, cals, a, p0 + vel * gap_frames[0]


def test_a_track_gap_is_filled_from_the_blobs_where_the_path_says(rig):
    from openptv2.merge_post import fill_gaps

    cpar, cals, a, truth_gap = _track_with_a_gap(rig)
    new = fill_gaps(a, a["pos"], cpar, cals, radius=1.5)
    assert len(new["frame"]) == 1 and new["frame"][0] == 4 and new["tid"][0] == 0
    assert (new["blob"][0] == 0).all()                        # a blob in every camera
    assert np.linalg.norm(new["pos"][0] - truth_gap) < 1e-3


def test_gap_filling_needs_blobs_short_gaps_and_enough_cameras(rig):
    from openptv2.merge_post import fill_gaps

    cpar, cals, a, _ = _track_with_a_gap(rig)
    far = dict(a, blobs={k: (v[0] + 30.0, v[1]) for k, v in a["blobs"].items()})
    assert len(fill_gaps(far, a["pos"], cpar, cals, radius=1.5)["frame"]) == 0          # no blob near the path
    cpar, cals, a2, _ = _track_with_a_gap(rig, gap_frames=(3, 4, 5, 6))
    assert len(fill_gaps(a2, a2["pos"], cpar, cals, max_gap=3)["frame"]) == 0           # gap of four frames
    assert len(fill_gaps(a2, a2["pos"], cpar, cals, max_gap=4)["frame"]) == 4
    two = dict(a, blobs={k: v for k, v in a["blobs"].items() if k[1] < 2})                # only two cameras have blobs
    assert len(fill_gaps(two, a["pos"], cpar, cals, min_cams=3)["frame"]) == 0
    assert len(fill_gaps(two, a["pos"], cpar, cals, min_cams=2)["frame"]) == 1
    short = dict(a, frame=a["frame"][:3], tid=a["tid"][:3], pos=a["pos"][:3], blob=a["blob"][:3],
                 centre=a["centre"][:3], sumg=a["sumg"][:3])
    assert len(fill_gaps(short, short["pos"], cpar, cals, min_rows=4)["frame"]) == 0     # too short a track


def test_hermite_interpolation_follows_a_curved_path_better_than_linear(rig):
    from openptv2.merge_post import _hermite

    p = lambda t: np.array([0.1 * t, 0.02 * t**2, 0.0])          # noqa: E731
    v = lambda t: np.array([0.1, 0.04 * t, 0.0])                 # noqa: E731
    got = _hermite(p(2), p(8), v(2), v(8), 3, 6)                  # frame 5 of a gap 2..8
    lin = p(2) + (p(8) - p(2)) * 3 / 6
    assert np.linalg.norm(got - p(5)) < 1e-9                      # exact for a quadratic path
    assert np.linalg.norm(lin - p(5)) > 0.1


def test_a_long_gap_is_bridged_with_growing_radius_and_hermite(rig):
    from openptv2.merge_post import fill_gaps

    cpar, cals, a, truth_gap = _track_with_a_gap(rig, gap_frames=(3, 4, 5, 6, 7))
    # blobs sit on the true (straight) path; ask for the long gap with the Hermite path and a mass check
    new = fill_gaps(a, a["pos"], cpar, cals, radius=1.0, max_gap=6, interp="hermite", min_rows=2,
                    radius_growth=0.2, mass_range=(0.7, 1.3))
    assert sorted(new["frame"].tolist()) == [3, 4, 5, 6, 7]


def test_mass_check_rejects_a_blob_that_is_too_bright_or_too_dim(rig):
    from openptv2.merge_post import fill_gaps

    cpar, cals, a, _ = _track_with_a_gap(rig)
    bright = dict(a, blobs={k: (v[0], np.array([300.0])) for k, v in a["blobs"].items()})   # 3x the signature
    assert len(fill_gaps(bright, a["pos"], cpar, cals, mass_range=(0.7, 1.3))["frame"]) == 0
    assert len(fill_gaps(bright, a["pos"], cpar, cals)["frame"]) == 1                          # no check: accepted
    dim = dict(a, blobs={k: (v[0], np.array([20.0])) for k, v in a["blobs"].items()})
    assert len(fill_gaps(dim, a["pos"], cpar, cals, mass_range=(0.7, 1.3))["frame"]) == 0
    ok = fill_gaps(a, a["pos"], cpar, cals, mass_range=(0.7, 1.3))
    assert len(ok["frame"]) == 1


def test_residual_target_recovers_a_hidden_particle_position():
    from openptv2.merge_post import birth_targets

    # camera 0, one blob holding a tracked particle (signature 100, predicted at (10, 10)) and an unseen one of
    # brightness 50 at (13, 10): the blob centre is the brightness-weighted mean (11, 10), grey sum 150
    frame = np.array([1])
    blob = np.array([[0]])
    pred = np.array([[[10.0, 10.0]]])
    sig = np.array([[100.0]])
    blobs = {(1, 0): (np.array([[11.0, 10.0], [40.0, 40.0]]), np.array([150.0, 90.0]))}
    counts = {(1, 0): np.array([[9, 3, 3], [9, 3, 3]])}
    t = birth_targets(frame, blob, pred, sig, blobs, counts, min_resid=0.3)[(1, 0)]
    assert t["kind"].tolist() == [0, 1]                         # the free blob and one residual target
    assert t["src"].tolist() == [1, 0]
    assert t["xy"][1] == pytest.approx([13.0, 10.0])
    assert t["sumg"][1] == pytest.approx(50.0)


def test_no_residual_target_when_the_mass_is_explained_or_unknown():
    from openptv2.merge_post import birth_targets

    frame = np.array([1])
    blob = np.array([[0]])
    blobs = {(1, 0): (np.array([[11.0, 10.0]]), np.array([105.0]))}
    counts = {(1, 0): np.array([[9, 3, 3]])}
    t = birth_targets(frame, blob, np.array([[[10.0, 10.0]]]), np.array([[100.0]]), blobs, counts, min_resid=0.3)
    assert len(t[(1, 0)]["xy"]) == 0                            # 105 vs 100: nothing hidden
    t2 = birth_targets(frame, blob, np.array([[[np.nan, np.nan]]]), np.array([[100.0]]),
                       {(1, 0): (np.array([[11.0, 10.0]]), np.array([200.0]))}, counts, min_resid=0.3)
    assert len(t2[(1, 0)]["xy"]) == 0                           # no trusted prediction: cannot place it


def test_fallback_position_places_a_hidden_particle_without_a_trusted_prediction():
    from openptv2.merge_post import birth_targets

    frame, blob = np.array([1]), np.array([[0]])
    blobs = {(1, 0): (np.array([[11.0, 10.0]]), np.array([150.0]))}
    counts = {(1, 0): np.array([[9, 3, 3]])}
    no_pred = np.array([[[np.nan, np.nan]]])
    t = birth_targets(frame, blob, no_pred, np.array([[100.0]]), blobs, counts, min_resid=0.3,
                      fallback_px=np.array([[[10.0, 10.0]]]))[(1, 0)]
    assert t["kind"].tolist() == [1] and t["xy"][0] == pytest.approx([13.0, 10.0])


def _hidden_scene(rig, excess):
    cpar, cals, pts, px = rig
    vpar = load_parameters(YAML)[1]
    # particle H at pts[0]: free blobs in cameras 0 and 1; in cameras 2 and 3 its spot lies inside the blob of a
    # tracked point (row 0) whose signature is 100; the blob's grey sum is 100 + excess
    blobs, counts = {}, {}
    hpx = px[0]
    for c in range(4):
        cent = np.vstack([hpx[c] + [0.3, 0.0], [5.0, 5.0]]) if c >= 2 else np.vstack([hpx[c], [5.0, 5.0]])
        sg = np.array([100.0 + excess, 90.0]) if c >= 2 else np.array([80.0, 90.0])
        blobs[(1, c)] = (cent, sg)
        counts[(1, c)] = np.array([[9, 3, 3], [9, 3, 3]])
    frame = np.array([1])
    blob = np.array([[-1, -1, 0, 0]])                            # row 0 uses blob 0 in cameras 2 and 3
    sig = np.array([[np.nan, np.nan, 100.0, 100.0]])
    return cpar, cals, vpar, frame, blob, sig, blobs, counts, pts[0]


def test_paired_birth_verified_by_excess_mass(rig):
    from openptv2.merge_post import paired_births

    cpar, cals, vpar, frame, blob, sig, blobs, counts, truth = _hidden_scene(rig, excess=80.0)
    b = paired_births(frame, blob, sig, blobs, counts, [1], cpar, cals, vpar)
    assert len(b["frame"]) == 1
    assert b["blob"][0].tolist() == [0, 0, 0, 0] and b["n_hidden"][0] == 2
    assert np.linalg.norm(b["pos"][0] - truth) < 0.05
    assert getattr(cpar, "pair_flag", 0) == 0                    # restored


def test_no_paired_birth_without_excess_mass(rig):
    from openptv2.merge_post import paired_births

    cpar, cals, vpar, frame, blob, sig, blobs, counts, _ = _hidden_scene(rig, excess=5.0)
    assert len(paired_births(frame, blob, sig, blobs, counts, [1], cpar, cals, vpar)["frame"]) == 0


def test_stamp_tnr_marks_the_first_user_of_each_blob(tmp_path):
    from openptv2.merge_post import stamp_tnr
    from openptv2.storage import RunStore

    st = RunStore(tmp_path / "r.zarr", mode="w")
    rows = np.zeros((3, 8))
    rows[:, 0] = np.arange(3)
    rows[:, 7] = 99
    for c in range(2):
        st.write_targets(c, 1, rows.copy())
    ids = np.array([[0, 2], [0, -1], [-1, 1]])                 # blob 0 of camera 0 is shared by rows 0 and 1
    st.write_correspondences(1, np.zeros((3, 3)), ids)
    stamp_tnr(st, [1], 2)
    t0 = np.asarray(st.root["targets/cam_0/frame_000001"])[:, 7]
    t1 = np.asarray(st.root["targets/cam_1/frame_000001"])[:, 7]
    assert t0.tolist() == [0, -1, -1]
    assert t1.tolist() == [-1, 2, 0]


def test_signature_estimate_resists_a_hidden_partner_in_most_frames():
    from openptv2.merge_post import estimate_signatures, row_signatures

    # one track, 20 frames, camera 0: alone (grey sum ~100) in 8 frames, an untracked partner hides in its blob in 12
    # frames (grey sum ~170). Nothing else is tracked, so every frame looks "alone" to the simple estimate.
    rng = np.random.default_rng(0)
    n = 20
    hidden = np.zeros(n, bool)
    hidden[4:16] = True
    sumg = np.where(hidden, 170.0, 100.0) + rng.normal(0, 3, n)
    frame = np.arange(n)
    tid = np.zeros(n, int)
    blob = np.zeros((n, 1), int)
    simple = row_signatures(tid, frame, blob, sumg[:, None])
    joint = estimate_signatures(tid, frame, blob, sumg[:, None])
    assert simple[0, 0] > 150                               # the median is taken over mostly merged frames
    assert abs(joint[0, 0] - 100) < 8                         # the joint estimate finds the particle's own brightness


def test_signature_estimate_shares_an_explained_blob_between_tracked_members():
    from openptv2.merge_post import estimate_signatures

    # tracks A (100) and B (50) alone for 6 frames each, then share one blob (150) for 6 frames
    rows = []
    for f in range(6):
        rows += [(f, 0, f * 2, 100.0), (f, 1, f * 2 + 1, 50.0)]
    for f in range(6, 12):
        rows += [(f, 0, 999, 150.0), (f, 1, 999, 150.0)]
    frame = np.array([r[0] for r in rows])
    tid = np.array([r[1] for r in rows])
    blob = np.array([[r[2]] for r in rows])
    sumg = np.array([[r[3]] for r in rows])
    sig = estimate_signatures(tid, frame, blob, sumg)
    assert sig[tid == 0, 0][0] == pytest.approx(100.0, rel=0.02)
    assert sig[tid == 1, 0][0] == pytest.approx(50.0, rel=0.02)


def test_cross_camera_signature_fixes_a_camera_where_the_partner_never_leaves():
    from openptv2.merge_post import estimate_signatures

    # 30 tracks seen in two cameras with gains 1.0 and 0.5; track 0 has a hidden partner in camera 1 in EVERY frame
    rng = np.random.default_rng(1)
    rows = []
    for t in range(30):
        b = rng.uniform(80, 200)
        for f in range(8):
            g0 = b * 1.0 * np.exp(rng.normal(0, 0.03))
            g1 = b * 0.5 * np.exp(rng.normal(0, 0.03)) * (1.8 if t == 0 else 1.0)
            rows.append((t, f, t * 100 + f, g0, g1))
    tid = np.array([r[0] for r in rows])
    frame = np.array([r[1] for r in rows])
    blob = np.array([[r[2], r[2]] for r in rows])
    sumg = np.array([[r[3], r[4]] for r in rows])
    plain = estimate_signatures(tid, frame, blob, sumg, cross_camera=False)
    cross = estimate_signatures(tid, frame, blob, sumg, cross_camera=True)
    true1 = sumg[tid == 0, 0].mean() * 0.5
    assert plain[tid == 0, 1][0] > 1.6 * true1                      # camera 1 alone cannot see it
    assert abs(cross[tid == 0, 1][0] / true1 - 1) < 0.1             # the other camera can
    assert np.allclose(cross[tid == 5], plain[tid == 5], rtol=0.05)  # clean tracks are left as they are


# the per-blob loop that birth_targets replaced, kept as the reference for the equivalence test
def birth_targets_reference(
    frame: np.ndarray,
    blob: np.ndarray,
    pred_px: np.ndarray,
    sig: np.ndarray,
    blobs: dict,
    counts: dict,
    min_resid: float = 0.5,
    max_shift_px: float = 3.0,
    fallback_px: np.ndarray | None = None,
) -> dict:
    """Virtual targets for births, per (frame, camera): the free blobs and the *residual targets*.

    A blob used by tracked points whose typical grey sums (``sig``) and trusted predicted pixel positions
    (``pred_px``) are known, and whose grey sum ``G`` exceeds the members' sum ``sum S_m`` by at least ``min_resid``
    times the camera's median signature, holds an unseen particle of brightness ``R = G - sum S_m``. The blob centre
    ``c`` is the brightness-weighted mean, so that particle sits at ``s = (G c - sum S_m p_m) / R``.
    ``blobs[(f, c)] = (centres, grey sums)``, ``counts[(f, c)] = (n, nx, ny)`` per blob.
    ``fallback_px`` (N, C, 2), if given, replaces a missing trusted prediction (e.g. the projection of the
    member's refined position).
    Returns ``{(f, c): dict(xy (k, 2), sumg (k,), npx (k, 3), src (k,), kind (k,))}`` with ``kind`` 0 = free blob,
    1 = residual target; ``src`` is the blob index the target comes from.
    """
    if fallback_px is not None:
        pred_px = np.where(np.isfinite(pred_px), pred_px, fallback_px)
    out = {}
    n_cams = blob.shape[1]
    med_sig = [np.nanmedian(sig[:, c]) if np.isfinite(sig[:, c]).any() else np.nan for c in range(n_cams)]
    for f in np.unique(frame):
        rows = np.flatnonzero(frame == f)
        for c in range(n_cams):
            if (int(f), c) not in blobs:
                continue
            cent, sg = blobs[(int(f), c)]
            npx = counts[(int(f), c)]
            used = blob[rows, c]
            members: dict = {}
            for r, b in zip(rows, used):
                if b >= 0:
                    members.setdefault(int(b), []).append(r)
            free = np.setdiff1d(np.arange(len(cent)), np.array(sorted(members), dtype=int))
            xy, s_, n_, src, kind = [cent[free]], [sg[free]], [npx[free]], [free], [np.zeros(len(free), int)]
            for b, mem in members.items():
                s_m = sig[mem, c]
                p_m = pred_px[mem, c]
                if not (np.all(np.isfinite(s_m)) and np.all(np.isfinite(p_m))):
                    continue
                resid = sg[b] - s_m.sum()
                if not (np.isfinite(med_sig[c]) and resid >= min_resid * med_sig[c]):
                    continue
                s = (sg[b] * cent[b] - (s_m[:, None] * p_m).sum(0)) / resid
                if np.linalg.norm(s - cent[b]) > max_shift_px:
                    continue
                xy.append(s[None, :])
                s_.append(np.array([resid]))
                n_.append(npx[b][None, :])
                src.append(np.array([b]))
                kind.append(np.array([1]))
            out[(int(f), c)] = {"xy": np.vstack(xy), "sumg": np.concatenate(s_), "npx": np.vstack(n_),
                                "src": np.concatenate(src).astype(int), "kind": np.concatenate(kind)}
    return out




def test_birth_targets_equal_the_reference_loop():
    from openptv2.merge_post import birth_targets

    rng = np.random.default_rng(3)
    n_fr, n_cams, per = 6, 3, 60
    frame = np.repeat(np.arange(n_fr), per)
    n = len(frame)
    blob = np.full((n, n_cams), -1)
    for c in range(n_cams):
        for f in range(n_fr):
            sel = np.flatnonzero(frame == f)
            blob[sel, c] = rng.integers(0, 45, len(sel))          # several rows share a blob
        blob[rng.random(n) < 0.15, c] = -1
    sig = rng.uniform(50, 200, (n, n_cams))
    sig[rng.random((n, n_cams)) < 0.1] = np.nan
    pred = rng.uniform(0, 20, (n, n_cams, 2))
    pred[rng.random((n, n_cams)) < 0.1] = np.nan
    blobs, counts = {}, {}
    for f in range(n_fr):
        for c in range(n_cams):
            if f == 2 and c == 1:
                continue                                          # a (frame, camera) without blobs
            cent = rng.uniform(0, 20, (60, 2))
            blobs[(f, c)] = (cent, rng.uniform(100, 700, 60))
            counts[(f, c)] = rng.integers(1, 9, (60, 3))
    fb = rng.uniform(0, 20, pred.shape)
    got = birth_targets(frame, blob, pred, sig, blobs, counts, min_resid=0.5, fallback_px=fb)
    ref = birth_targets_reference(frame, blob, pred, sig, blobs, counts, min_resid=0.5, fallback_px=fb)
    assert got.keys() == ref.keys() and sum(len(v["src"]) for v in ref.values()) > 100
    assert any((v["kind"] == 1).any() for v in ref.values())
    for k in ref:
        for name in ("xy", "sumg", "npx", "src", "kind"):
            np.testing.assert_allclose(got[k][name], ref[k][name], rtol=1e-12, err_msg=f"{k} {name}")


def _birth_scene(rig, sumg):
    """One hidden particle seen as a residual target in every camera, with the given grey sums."""
    cpar, cals, pts, px = rig
    vpar = load_parameters(YAML)[1]
    # a few unrelated free blobs of grey sum 100 give every camera its "typical brightness"
    background = np.array([[3.0, 3.0], [200.0, 40.0], [400.0, 300.0], [30.0, 500.0], [610.0, 90.0]])
    targets = {}
    for c in range(4):
        xy = np.vstack([px[0:1, c, :], background + 7.0 * c])
        targets[(1, c)] = {"xy": xy, "sumg": np.array([float(sumg[c])] + [100.0] * len(background)),
                           "npx": np.tile([[9, 3, 3]], (len(xy), 1)), "src": np.arange(len(xy)),
                           "kind": np.array([1] + [0] * len(background))}
    return cpar, cals, vpar, targets, pts[0]


def test_births_whose_views_differ_in_brightness_are_dropped_on_request(rig):
    from openptv2.merge_post import birth_points

    cpar, cals, vpar, targets, truth = _birth_scene(rig, [100, 100, 100, 100])
    b = birth_points(targets, [1], cpar, cals, vpar, brightness_width=0.3)
    assert len(b["frame"]) == 1 and np.linalg.norm(b["pos"][0] - truth) < 0.05       # equal brightness: kept

    # camera 4 sees four times the light (ln 4 = 1.39): not one particle
    cpar, cals, vpar, targets, _ = _birth_scene(rig, [100, 100, 100, 400])
    assert len(birth_points(targets, [1], cpar, cals, vpar)["frame"]) == 1            # off by default: kept
    assert len(birth_points(targets, [1], cpar, cals, vpar, brightness_width=0.5)["frame"]) == 0
    assert len(birth_points(targets, [1], cpar, cals, vpar, brightness_width=2.0)["frame"]) == 1
