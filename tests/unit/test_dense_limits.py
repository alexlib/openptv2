"""Limits that stopped dense runs (more than 10,000 / 20,000 targets per camera).

See docs/plans/2026-12-04-beyond-20k-targets.md. Each test here uses a scene
denser than the limit it removes.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.ci


# --------------------------------------------------------------------------
# 1. Detection used to stop at 10,000 targets per image, without a warning
# --------------------------------------------------------------------------
def _spot_grid(n_side, pitch=6, size=3, imsize=None):
    """n_side x n_side separate bright square spots, `pitch` px apart."""
    imsize = imsize or n_side * pitch + pitch
    img = np.zeros((imsize, imsize), dtype=np.uint8)
    for r in range(n_side):
        for c in range(n_side):
            y0, x0 = pitch + r * pitch, pitch + c * pitch
            img[y0 : y0 + size, x0 : x0 + size] = 200
    return img


def _tpar():
    from openptv2.parameters import TargetParams

    tpar = TargetParams()
    tpar.set_grey_thresholds(np.array([100, 100, 100, 100], dtype=np.int32))
    tpar.set_max_discontinuity(50)
    tpar.set_pixel_count_bounds((4, 100))
    tpar.set_xsize_bounds((1, 10))
    tpar.set_ysize_bounds((1, 10))
    tpar.set_min_sum_grey(100)
    return tpar


def test_target_recognition_finds_more_than_10000_targets():
    from openptv2.parameters import ControlParams
    from openptv2.segmentation import target_recognition

    img = _spot_grid(200)  # 40,000 spots
    cpar = ControlParams(num_cams=4)
    cpar.set_image_size((img.shape[1], img.shape[0]))

    targets = target_recognition(img, _tpar(), cam=0, cpar=cpar)

    assert len(targets) == 200 * 200
    ys = np.array([t.y for t in targets])
    assert ys.max() > 0.9 * img.shape[0]  # the bottom of the image too


# --------------------------------------------------------------------------
# 2. Tracker frame buffers were sized from particle counts only
# --------------------------------------------------------------------------
class _Spar:
    def get_first(self):
        return 1

    def get_last(self):
        return 2


def test_tracker_buffers_hold_every_target(tmp_path):
    """Cameras usually see more targets than there are particles (ghosts,
    targets seen by one camera). Frame.read refuses a camera with more
    targets than max_targets, so sizing from particles alone stopped runs."""
    from openptv2.storage import RunStore
    from openptv2.tracker import _estimate_max_targets

    store = RunStore(tmp_path / "run.zarr", mode="w")
    n_parts, n_targets = 9000, 24000
    for f in (1, 2):
        store.write_correspondences(f, np.zeros((n_parts, 3)), np.zeros((n_parts, 4), int))
        for c in range(4):
            tg = np.zeros((n_targets if c == 2 else 100, 8))
            tg[:, 7] = -1
            store.write_targets(c, f, tg)

    max_targets = _estimate_max_targets(_Spar(), {}, store)

    assert max_targets >= n_targets


def test_store_counts_targets_without_reading_them(tmp_path):
    from openptv2.storage import RunStore

    store = RunStore(tmp_path / "run.zarr", mode="w")
    store.write_targets(1, 7, np.zeros((321, 8)))
    assert store.num_targets(1, 7) == 321
    assert store.num_targets(0, 7) == 0  # nothing stored


# --------------------------------------------------------------------------
# 4. Link candidates past 80 were dropped by arrival order, not quality
# --------------------------------------------------------------------------
POSI = 80


def test_link_candidates_keep_the_best_80():
    """Lower scores are better. The list holds 80; a later, better candidate
    used to be dropped once it was full. The loser retry falls back on the
    whole list, so it matters beyond the best one."""
    from openptv2.algorithms.track_kernels_corr import _register_link_candidate

    decis = np.zeros((1, POSI), dtype=np.float64)
    links = np.full((1, POSI), -999, dtype=np.int32)
    inlist = np.zeros(1, dtype=np.int32)
    scores = np.arange(120, 0, -1, dtype=np.float64)  # each better than the last
    for cand, rr in enumerate(scores):
        _register_link_candidate(decis, links, inlist, 0, rr, cand)

    assert inlist[0] == POSI
    assert sorted(links[0]) == list(range(40, 120))  # the 80 best
    assert sorted(decis[0]) == list(range(1, 81))


def test_link_candidates_up_to_80_are_kept_in_order():
    from openptv2.algorithms.track_kernels_corr import _register_link_candidate

    decis = np.zeros((1, POSI), dtype=np.float64)
    links = np.full((1, POSI), -999, dtype=np.int32)
    inlist = np.zeros(1, dtype=np.int32)
    rng = np.random.default_rng(0)
    scores = rng.random(POSI)
    for cand, rr in enumerate(scores):
        _register_link_candidate(decis, links, inlist, 0, rr, cand)

    assert inlist[0] == POSI
    assert list(links[0]) == list(range(POSI))
    assert np.array_equal(decis[0], scores)


def test_register_link_candidate_keeps_the_best_80():
    from openptv2.algorithms.tracking_frame_buf import Pathinfo, register_link_candidate

    path = Pathinfo()
    for cand, rr in enumerate(np.arange(120, 0, -1, dtype=np.float64)):
        register_link_candidate(path, rr, cand)

    assert path.inlist == POSI
    assert sorted(path.linkdecis) == list(range(40, 120))


# --------------------------------------------------------------------------
# 3. Epipolar candidates: stored as found (CSR), 4-camera loops reordered
# --------------------------------------------------------------------------
def _random_adjacency(rng, n_targets, max_cands):
    """Random candidate lists for 4 cameras, as the matchers take them:
    distinct targets in each list, positive corr and dist."""
    num_cams = 4
    p1 = np.full((num_cams, num_cams, n_targets), -1, dtype=np.int32)
    n = np.zeros((num_cams, num_cams, n_targets), dtype=np.int32)
    off = np.zeros((num_cams, num_cams, n_targets), dtype=np.int64)
    p2, corr, dist = [], [], []
    for c1 in range(num_cams - 1):
        for c2 in range(c1 + 1, num_cams):
            for i in range(n_targets):
                p1[c1, c2, i] = i
                m = int(rng.integers(0, max_cands + 1))
                off[c1, c2, i] = len(p2)
                n[c1, c2, i] = m
                p2.extend(rng.choice(n_targets, m, replace=False))
                corr.extend(rng.uniform(1.0, 10.0, m))
                dist.extend(rng.uniform(0.1, 1.0, m))
    return (
        p1, n, off,
        np.array(p2, dtype=np.int32),
        np.array(corr, dtype=np.float64),
        np.array(dist, dtype=np.float64),
    )


@pytest.mark.parametrize("seed", range(5))
def test_four_camera_matching_agrees_with_the_reference(seed):
    """The compiled matcher checks cameras 2-3 before going over camera 4
    (liboptv 2b08c1b); the pure-Python one looks them up in dicts. Same
    cliques, same order."""
    from openptv2.algorithms.correspondences import (
        _four_camera_matching_fast_py,
        four_camera_matching,
    )

    rng = np.random.default_rng(seed)
    n_targets = 12  # few targets, many candidates: many cliques
    arrays = _random_adjacency(rng, n_targets, max_cands=8)
    size = 100000
    out = []
    for fcm in (four_camera_matching, _four_camera_matching_fast_py):
        sp = np.full((size, 4), -1, dtype=np.int32)
        sc = np.zeros(size, dtype=np.float64)
        m = fcm(*arrays, n_targets, 2.0, sp, sc, size)
        out.append((m, sp[:m].copy(), sc[:m].copy()))

    (m1, p1, c1), (m2, p2, c2) = out
    assert m1 > 0
    assert m1 == m2
    assert np.array_equal(p1, p2)
    assert np.allclose(c1, c2, rtol=1e-12)
