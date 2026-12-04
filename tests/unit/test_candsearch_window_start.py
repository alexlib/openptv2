"""The candidate searches must start at the first target inside the window.

Targets are sorted (by y for the tracking searches, by x for the epipolar
search). Each search used to find its starting point with a halving jump
(j0 = n/2, dj = n/4, ...) followed by a fixed step back of 12 "due to
truncation". The jump can end up to log2(n) places past the window's edge, so
from 8190 targets on the first targets of a window were never looked at
(worst case 6 at 262,143 targets). liboptv fixed it in 2115799
(openptv, feature/dynamic-max-targets) with an exact lower-bound search; the
same search was copied into seven places here.

The smallest case: 8190 targets, and a window that holds only the first one.
The old search started at index 1 and found nothing.
"""

import numpy as np
import pytest

from openptv2.algorithms.epi import MAXCAND, Coord2d, find_candidate
from openptv2.algorithms.parameters import ControlPar, VolumePar
from openptv2.algorithms.track import candsearch_in_pix, candsearch_in_pix_rest
from openptv2.algorithms.track_kernels_pixel import (
    _candsearch_in_pix_rest_nogil,
    candsearch_in_pix_fast_nogil,
)
from openptv2.algorithms.track_kernels_search import (
    candsearch_in_pix_fast,
    candsearch_in_pix_rest_fast,
)
from openptv2.algorithms.tracking_frame_buf import Target

pytestmark = pytest.mark.ci

N = 8190  # smallest number of targets at which the old search skipped one
IMX = IMY = 2000.0
TR_UNUSED = -1
PT_UNUSED = -999


def _column(n=N):
    """n targets sorted by y, 0.1 px apart; target 0 is alone in its window."""
    y = (1.0 + 0.1 * np.arange(n)).astype(np.float64)
    x = np.full(n, 500.0)
    return x, y


# window around target 0 (x=500, y=1.0) that holds no other target
CENT = (500.0, 1.0)
HALF = 0.05


def _used(n):
    return np.arange(n, dtype=np.int32)  # tnr >= 0: taken by a particle


def _unused(n):
    return np.full(n, TR_UNUSED, dtype=np.int32)


def test_candsearch_in_pix_fast_finds_first_target():
    x, y = _column()
    p = candsearch_in_pix_fast(
        x, y, _used(N), N, *CENT, HALF, HALF, HALF, HALF, IMX, IMY, TR_UNUSED
    )
    assert p[0] == 0


def test_candsearch_in_pix_rest_fast_finds_first_target():
    x, y = _column()
    best, count = candsearch_in_pix_rest_fast(
        x, y, _unused(N), N, *CENT, HALF, HALF, HALF, HALF, IMX, IMY, TR_UNUSED
    )
    assert (best, count) == (0, 1)


def test_candsearch_in_pix_fast_nogil_finds_first_target():
    x, y = _column()
    idx = np.empty(4, dtype=np.int32)
    dist = np.empty(4, dtype=np.float64)
    candsearch_in_pix_fast_nogil(
        x, y, _used(N), N, *CENT, HALF, HALF, HALF, HALF, IMX, IMY,
        TR_UNUSED, 4, idx, dist,
    )
    assert idx[0] == 0


def test_candsearch_in_pix_rest_nogil_finds_first_target():
    x, y = _column()
    best = _candsearch_in_pix_rest_nogil(
        x, y, _unused(N), N, *CENT, HALF, HALF, HALF, HALF, IMX, IMY, TR_UNUSED
    )
    assert best == 0


def _targets(tnr):
    x, y = _column()
    return [Target(pnr=i, x=x[i], y=y[i], tnr=int(tnr[i])) for i in range(N)]


def test_candsearch_in_pix_finds_first_target():
    cpar = ControlPar(imx=int(IMX), imy=int(IMY))
    p = candsearch_in_pix(_targets(_used(N)), N, *CENT, HALF, HALF, HALF, HALF, cpar)
    assert p[0] == 0


def test_candsearch_in_pix_rest_finds_first_target():
    cpar = ControlPar(imx=int(IMX), imy=int(IMY))
    p = [PT_UNUSED]
    count = candsearch_in_pix_rest(
        _targets(_unused(N)), N, *CENT, HALF, HALF, HALF, HALF, p, cpar
    )
    assert (count, p[0]) == (1, 0)


def test_find_candidate_finds_first_point(monkeypatch):
    """Epipolar search, sorted by x: point 0 alone on a short line."""
    import openptv2.algorithms.trafo as trafo

    # zero distortion: correct_brown_affin is the identity (see test_epi_coverage)
    monkeypatch.setattr(trafo, "correct_brown_affin", lambda x, y, *a, **k: (x, y))
    from openptv2.algorithms.calibration import (
        AddedPar,
        Calibration,
        Exterior,
        Glass,
        Interior,
    )

    xs = np.concatenate([[-40.0], -37.0 + 0.008 * np.arange(N - 1)])
    ys = np.concatenate([[0.0], np.full(N - 1, 10.0)])
    crd = [Coord2d(pnr=i, x=xs[i], y=ys[i]) for i in range(N)]
    pix = [Target(pnr=i, x=xs[i], y=ys[i], n=10, nx=5, ny=5, sumg=100) for i in range(N)]
    ext = Exterior(x0=0.0, y0=0.0, z0=100.0)
    ext.dm = np.eye(3)
    cal = Calibration(
        ext_par=ext,
        int_par=Interior(xh=0.0, yh=0.0, cc=100.0),
        glass_par=Glass(vec_x=0.0, vec_y=0.0, vec_z=50.0),
        added_par=AddedPar(),
    )
    vpar = VolumePar(
        X_lay=(-50.0, 50.0), Zmin_lay=(-50.0, -50.0), Zmax_lay=(50.0, 50.0),
        cn=0.5, cnx=0.5, cny=0.5, csumg=0.5, eps0=1.0,
    )
    cpar = ControlPar(imx=1000, imy=1000, pix_x=0.1, pix_y=0.1)
    cp = np.zeros(MAXCAND + 1, dtype=np.int32)
    ct = np.zeros(MAXCAND + 1, dtype=np.float64)
    cc = np.zeros(MAXCAND + 1, dtype=np.float64)

    count = find_candidate(
        crd, pix, N, -41.0, 0.0, -39.0, 0.0, 10, 5, 5, 100, cp, ct, cc, vpar, cpar, cal
    )
    assert count == 1
    assert cp[0] == 0


# --------------------------------------------------------------------------
# Random scenes, compared with a brute-force search
# --------------------------------------------------------------------------
def _brute_nearest(x, y, ok, cx, cy, h, k):
    xmin, xmax = max(cx - h, 0.0), min(cx + h, IMX)
    ymin, ymax = max(cy - h, 0.0), min(cy + h, IMY)
    inside = ok & (x > xmin) & (x < xmax) & (y > ymin) & (y < ymax)
    j = np.flatnonzero(inside)
    d = np.hypot(cx - x[j], cy - y[j])
    return list(j[np.argsort(d)][:k])


@pytest.mark.parametrize("n", [100, 8190, 16380, 32734, 45055, 70000])
def test_window_searches_match_brute_force(n):
    rng = np.random.default_rng(n)
    y = np.sort(rng.uniform(0.0, IMY, n))
    x = rng.uniform(0.0, IMX, n)
    tnr_used = np.where(rng.random(n) < 0.8, np.arange(n), TR_UNUSED).astype(np.int32)
    tnr_unused = np.where(tnr_used == TR_UNUSED, TR_UNUSED, 0).astype(np.int32)
    idx = np.empty(8, dtype=np.int32)
    dist = np.empty(8, dtype=np.float64)

    # windows centred on targets, so that their edges sit next to one, plus
    # windows that start just above a target (the case the old search missed)
    centres = [(x[j], y[j]) for j in rng.integers(0, n, 150)]
    centres += [(x[j], y[j] + 2.0 - 1e-9) for j in rng.integers(0, n, 150)]
    for cx, cy in centres:
        h = 2.0
        used = _brute_nearest(x, y, tnr_used >= 0, cx, cy, h, 8)
        unused = _brute_nearest(x, y, tnr_unused == TR_UNUSED, cx, cy, h, 1)

        p = candsearch_in_pix_fast(
            x, y, tnr_used, n, cx, cy, h, h, h, h, IMX, IMY, TR_UNUSED
        )
        assert [q for q in p if q != PT_UNUSED] == used[:4]

        candsearch_in_pix_fast_nogil(
            x, y, tnr_used, n, cx, cy, h, h, h, h, IMX, IMY, TR_UNUSED, 8, idx, dist
        )
        assert [q for q in idx if q != PT_UNUSED] == used

        best, count = candsearch_in_pix_rest_fast(
            x, y, tnr_unused, n, cx, cy, h, h, h, h, IMX, IMY, TR_UNUSED
        )
        assert ([best] if count else []) == unused

        best = _candsearch_in_pix_rest_nogil(
            x, y, tnr_unused, n, cx, cy, h, h, h, h, IMX, IMY, TR_UNUSED
        )
        assert ([best] if best != TR_UNUSED else []) == unused
