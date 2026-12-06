"""Multi-camera correspondence matching.

Translation of lib/src/correspondences.c and lib/include/correspondences.h.

Establishes correspondences between detected targets across 2-4 cameras
using epipolar geometry and clique finding.

Adjacency data is stored in flat typed memoryview arrays (not Python objects),
so that the O(n^4) clique-finding loops compile to pure C pointer arithmetic.
"""

import operator
from functools import partial

import cython
import numpy as np

if cython.compiled:
    from cython.cimports.libc.math import fabs as c_fabs
    from cython.cimports.libc.math import sqrt as c_sqrt
else:
    from math import fabs as c_fabs
    from math import sqrt as c_sqrt

from .epi import MAXCAND

NMAX = 20240

#: Epipolar candidates kept per target and camera pair (see set_candidate_limit).
_candidate_limit = MAXCAND


def set_candidate_limit(n):
    """Keep at most ``n`` epipolar candidates per target and camera pair: the
    best ``n`` by corr/dist (closeness to the epipolar line and similarity of
    size and brightness). ``None`` keeps all. Default 200 (``MAXCAND``).
    A run sets it from its YAML, ``criteria.candidate_limit``; call this for
    direct use of the algorithms.

    Until 2026-12 the list was cut at the 200th candidate in x order, whatever
    its quality, so the true partner could be the one dropped.

    ``n`` is at least 2: a target left with one candidate would be taken for an
    unambiguous match by the pair stage. A low limit loses particles (liboptv
    measured 0.802 of the particles found with 50, against 0.911 with 200 or no
    limit, 142,000 targets per camera, 1 px band).

    Why not ``None`` by default: the 4-camera search costs about the product
    of the list lengths, so without a limit an over-wide band can make a frame
    take hours, and liboptv found no particle more without the limit than with
    the best 200. Reconsider no limit when the warning that lists reached the
    limit is common on well-calibrated data, and a sample of frames run with
    ``set_candidate_limit(None)`` finds clearly more particles: then the true
    partner is ranked low by corr/dist (e.g. a systematic calibration error puts
    it farther from the line than the ghosts), and the ranking, not the limit,
    is the problem to look at next. See
    docs/plans/2026-12-04-beyond-20k-targets.md, item 3.
    """
    global _candidate_limit
    if n is not None:
        n = int(n)
        if n < 2:
            raise ValueError(
                f"candidate limit must be at least 2 or None, got {n}: a target left "
                "with one candidate would be taken for an unambiguous match"
            )
    _candidate_limit = n


def get_candidate_limit():
    """The epipolar candidate limit in use (None: no limit)."""
    return _candidate_limit
#: Initial rows of the candidate buffer per camera. The buffer holds every candidate match a stage finds before the
#: best ones are taken; with a wide epipolar band (criteria.eps0) and dense seeding a frame can need far more rows
#: than this, so a stage that fills it is run again on a buffer twice as large (see ``_run_matching_stage``).
CANDIDATE_ROWS_PER_CAM = NMAX
#: Hard cap (rows) on the growing candidate buffer, a memory guard (about 0.4 GB at the cap). Reaching it drops the
#: remaining candidates, and says so with a RuntimeWarning: this used to happen silently at 4 * NMAX rows.
MAX_CANDIDATE_ROWS = 1 << 23
#: A stage that fills its buffer is run again on a buffer sized from how far it got (rows written / share of the
#: targets visited), with this margin because the candidates are not spread evenly over the targets, and at most this
#: many times larger than the buffer it filled (the retry stays the safety net, so a poor estimate costs one more run).
GROWTH_MARGIN = 1.5
MAX_GROWTH_PER_STEP = 128
#: Warn (once) when a stage finds this many candidates and at least this many per target: the epipolar band is far
#: too wide for the data (about 0.5 candidates per target is normal, hundreds is not).
WARN_CANDIDATES_ABS = 100_000
WARN_CANDIDATES_PER_TARGET = 20
PT_UNUSED = -999


@cython.cfunc
@cython.nogil
@cython.boundscheck(False)
@cython.wraparound(False)
def _bisect_left(arr: cython.double[:], n: cython.int, value: cython.double) -> cython.int:
    """Index of the first element >= ``value`` in an ascending array of length ``n``.

    Same result as ``int(np.searchsorted(arr, value))``, but as a plain C loop
    instead of numpy's per-call Python/ufunc dispatch. Called once per source
    target inside ``_build_adjacency_for_pair``'s hot loop -- thousands of
    times per frame -- where the numpy call's own dispatch overhead dominated.
    """
    lo: cython.int = 0
    hi: cython.int = n
    mid: cython.int
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------------------
# Output data type — NTupel is the external result of the matching pipeline.
# It is only created / consumed once per frame (not in hot loops), so the
# Python-level overhead is negligible.
# ---------------------------------------------------------------------------


@cython.cclass
class NTupel:
    """A correspondence match across multiple cameras.

    ``p[cam]`` is an INDEX into that camera's x-sorted ``corrected[cam]``
    list (from ``correct_frame``), for every camera -- not a pnr, despite
    ``find_candidate``'s per-candidate output being loosely called "pnr"
    elsewhere. Translate to the real particle identity with
    ``corrected[cam][p[cam]].pnr`` (see ``openptv2.correspondences.
    correspondences``, which does this uniformly for all cameras).
    """

    p = cython.declare(object, visibility="public")
    corr = cython.declare(cython.double, visibility="public")

    def __init__(self, p=None, corr=0.0):
        if p is None:
            self.p = [-1, -1, -1, -1]
        else:
            self.p = p
        self.corr = corr


# ---------------------------------------------------------------------------
# Sorting helpers (preserved for test compatibility)
# ---------------------------------------------------------------------------


@cython.ccall
def quicksort_target_y(pix):
    """Sort target list by y coordinate in place using Timsort."""

    pix.sort(key=operator.attrgetter("y"))


@cython.ccall
def quicksort_coord2d_x(crd):
    """Sort Coord2d list by x coordinate in place using Timsort."""

    crd.sort(key=operator.attrgetter("x"))


# ---------------------------------------------------------------------------
# Flat-array adjacency storage
#
# Instead of a Python list-of-lists-of-Correspond-objects we use contiguous
# typed arrays. Per target (c1, c2, i):
#
#   p1_arr[c1, c2, i]   — p1 of the i-th target in camera c1 w.r.t. c2
#   n_arr[c1, c2, i]    — number of candidate matches for that target
#   off_arr[c1, c2, i]  — where its candidates start in the flat arrays below
#
# and per candidate, j = 0 .. n_arr[c1, c2, i] - 1, at k = off_arr[c1, c2, i] + j:
#
#   p2_arr[k]   — candidate target index in camera c2
#   corr_arr[k] — correlation value
#   dist_arr[k] — distance (tolerance)
#
# The candidates are stored as found (CSR layout), so memory follows their
# number. They used to sit in (num_cams, num_cams, max_targets, MAXCAND + 1)
# arrays, 201 slots per target whatever was found: about 24 KB per target in
# use for 4 cameras, 3.4 GB at 142,000 targets.
#
# Only the upper triangle (c1 < c2) is used, matching the original C code.
# ---------------------------------------------------------------------------


@cython.ccall
def allocate_adjacency_arrays(num_cams: cython.int, target_counts):
    """Allocate flat adjacency arrays.

    Args:
        num_cams: number of cameras (2-4).
        target_counts: per-camera target count (length num_cams).

    Returns:
        Tuple (p1_arr, n_arr, off_arr). The candidates themselves come from
        :func:`match_pairs`, which fills n_arr and off_arr.
    """
    max_targets = max(target_counts)
    tc_view = np.asarray(target_counts, dtype=np.int32)

    p1_arr = np.full((num_cams, num_cams, max_targets), -1, dtype=np.int32)
    n_arr = np.zeros((num_cams, num_cams, max_targets), dtype=np.int32)
    off_arr = np.zeros((num_cams, num_cams, max_targets), dtype=np.int64)

    c1: cython.int
    c2: cython.int
    i: cython.int
    for c1 in range(num_cams - 1):
        for c2 in range(c1 + 1, num_cams):
            for i in range(tc_view[c1]):
                p1_arr[c1, c2, i] = i

    return p1_arr, n_arr, off_arr


# ---------------------------------------------------------------------------
# Per-pair candidate search
# ---------------------------------------------------------------------------


@cython.cfunc
@cython.inline
@cython.exceptval(check=False)
def _cand_quality(corr: cython.double, dist: cython.double) -> cython.double:
    """corr/dist, the order in which candidates are kept; on the line is best."""
    if dist > 0.0:
        return corr / dist
    return 1e308


def _build_adjacency_for_pair(
    i1: cython.int,
    i2: cython.int,
    n_arr,
    corrected,
    frm,
    vpar,
    cpar,
    calib,
):
    """Build adjacency entries for one camera pair.

    Fills n_arr[i1, i2, :] and returns ``(off, p2, corr, dist)`` for this pair:
    the candidates of target i are p2[off[i] : off[i] + n_arr[i1, i2, i]], in the
    order found. The buffers grow as needed (see the CSR note above).

    Module-level for compatibility with ThreadPoolExecutor.

    Speedups applied:
    * :func:`epi_mm_batch` computes all N epipolar bounding boxes in one
      vectorised call (replacing N individual :func:`epi_mm` calls).
    * :func:`_bisect_left`, a typed C loop, finds the epipolar-band start on
      the x-sorted destination array in O(log M) -- replacing both the manual
      bisection previously inside :func:`find_candidate` and (later)
      :func:`numpy.searchsorted`, whose per-call Python/ufunc dispatch
      dominated this loop when profiled.
    * Quality-ratio checks and distance filtering are applied inline,
      avoiding Python function-call overhead for :func:`find_candidate`.
    """
    from .epi import MAXCAND, epi_mm_batch
    from .trafo import correct_brown_affin

    n1: cython.int = frm.num_targets[i1]
    n2: cython.int = frm.num_targets[i2]

    off_np = np.zeros(max(n1, 0), dtype=np.int64)
    if n1 == 0 or n2 == 0:
        return off_np, np.empty(0, np.int32), np.empty(0, np.float64), np.empty(0, np.float64)

    # ------------------------------------------------------------------ #
    # Build SoA views of cam1 and cam2 corrected coordinates once.        #
    # ------------------------------------------------------------------ #
    src_x = np.empty(n1, dtype=np.float64)
    src_y = np.empty(n1, dtype=np.float64)
    src_pnr = np.empty(n1, dtype=np.int32)
    for ii in range(n1):
        src_x[ii] = corrected[i1][ii].x
        src_y[ii] = corrected[i1][ii].y
        src_pnr[ii] = corrected[i1][ii].pnr

    dst_x = np.empty(n2, dtype=np.float64)
    dst_y = np.empty(n2, dtype=np.float64)
    dst_pnr = np.empty(n2, dtype=np.int32)
    for jj in range(n2):
        dst_x[jj] = corrected[i2][jj].x
        dst_y[jj] = corrected[i2][jj].y
        dst_pnr[jj] = corrected[i2][jj].pnr

    # Target quality attributes for cam2 targets (indexed by x-sorted order)
    targ2_n = np.empty(n2, dtype=np.float64)
    targ2_nx = np.empty(n2, dtype=np.float64)
    targ2_ny = np.empty(n2, dtype=np.float64)
    targ2_sumg = np.empty(n2, dtype=np.float64)
    for jj in range(n2):
        p = dst_pnr[jj]
        targ2_n[jj] = frm.targets[i2][p].n
        targ2_nx[jj] = frm.targets[i2][p].nx
        targ2_ny[jj] = frm.targets[i2][p].ny
        targ2_sumg[jj] = frm.targets[i2][p].sumg

    # ------------------------------------------------------------------ #
    # Batch epipolar boxes — one vectorised call instead of n1 individual #
    # epi_mm calls.                                                        #
    # ------------------------------------------------------------------ #
    xmin_all, ymin_all, xmax_all, ymax_all = epi_mm_batch(
        src_x, src_y, calib[i1], calib[i2], cpar.mm, vpar
    )

    # ------------------------------------------------------------------ #
    # Sensor bounds for cam2 (matches find_candidate's boundary filter).  #
    # ------------------------------------------------------------------ #
    cal2 = calib[i2]
    k1 = cal2.added_par.k1
    k2 = cal2.added_par.k2
    k3 = cal2.added_par.k3
    p1c = cal2.added_par.p1
    p2c = cal2.added_par.p2
    scx = cal2.added_par.scx
    she = cal2.added_par.she
    xh = cal2.int_par.xh
    yh = cal2.int_par.yh
    pix_x = cpar.pix_x
    pix_y = cpar.pix_y
    imx = cpar.imx
    imy = cpar.imy
    xmin_s = -pix_x * imx / 2.0 - xh
    xmax_s = pix_x * imx / 2.0 - xh
    ymin_s = -pix_y * imy / 2.0 - yh
    ymax_s = pix_y * imy / 2.0 - yh
    xmin_c, ymin_c = correct_brown_affin(xmin_s, ymin_s, k1, k2, k3, p1c, p2c, scx, she)
    xmax_c, ymax_c = correct_brown_affin(xmax_s, ymax_s, k1, k2, k3, p1c, p2c, scx, she)

    eps: cython.double = vpar.eps0
    cn: cython.double = vpar.cn
    cnx: cython.double = vpar.cnx
    cny: cython.double = vpar.cny
    csumg: cython.double = vpar.csumg

    # Candidates of this pair, as found; they grow by doubling
    lim: cython.longlong = -1 if _candidate_limit is None else _candidate_limit
    cap: cython.longlong = max(16, 4 * n1)
    p2_np = np.empty(cap, dtype=np.int32)
    corr_np = np.empty(cap, dtype=np.float64)
    dist_np = np.empty(cap, dtype=np.float64)
    off_v: cython.longlong[:] = off_np
    p2_v: cython.int[:] = p2_np
    corr_v: cython.double[:] = corr_np
    dist_v: cython.double[:] = dist_np
    pos: cython.longlong = 0

    # Typed views for the loop below: on plain arrays every element access
    # went through Python, which made this search the slowest part of
    # matching at high target counts.
    src_n = np.empty(n1, dtype=np.float64)
    src_nx = np.empty(n1, dtype=np.float64)
    src_ny = np.empty(n1, dtype=np.float64)
    src_sumg = np.empty(n1, dtype=np.float64)
    for ii in range(n1):
        if src_x[ii] == PT_UNUSED:  # skipped in the loop; its pnr may be no index
            src_n[ii] = src_nx[ii] = src_ny[ii] = src_sumg[ii] = 0.0
            continue
        t1 = frm.targets[i1][src_pnr[ii]]
        src_n[ii] = t1.n
        src_nx[ii] = t1.nx
        src_ny[ii] = t1.ny
        src_sumg[ii] = t1.sumg
    sx_v: cython.double[:] = src_x
    sn_v: cython.double[:] = src_n
    snx_v: cython.double[:] = src_nx
    sny_v: cython.double[:] = src_ny
    ssumg_v: cython.double[:] = src_sumg
    dx_v: cython.double[:] = dst_x
    dy_v: cython.double[:] = dst_y
    tn_v: cython.double[:] = targ2_n
    tnx_v: cython.double[:] = targ2_nx
    tny_v: cython.double[:] = targ2_ny
    tsumg_v: cython.double[:] = targ2_sumg
    xmin_v: cython.double[:] = np.ascontiguousarray(xmin_all, dtype=np.float64)
    ymin_v: cython.double[:] = np.ascontiguousarray(ymin_all, dtype=np.float64)
    xmax_v: cython.double[:] = np.ascontiguousarray(xmax_all, dtype=np.float64)
    ymax_v: cython.double[:] = np.ascontiguousarray(ymax_all, dtype=np.float64)

    i: cython.int
    j: cython.int
    lo: cython.int
    count: cython.int
    start: cython.longlong
    worst: cython.longlong
    k: cython.longlong
    q: cython.double
    q_worst: cython.double
    over: cython.bint

    for i in range(n1):
        off_v[i] = pos
        start = pos
        over = False
        if sx_v[i] == PT_UNUSED:
            continue

        xa: cython.double = xmin_v[i]
        ya: cython.double = ymin_v[i]
        xb: cython.double = xmax_v[i]
        yb: cython.double = ymax_v[i]

        # Compute slope before any swapping (mirrors find_candidate)
        if xa == xb:
            xb += 1e-10
        m_line: cython.double = (yb - ya) / (xb - xa)
        b_line: cython.double = ya - m_line * xa

        if xa > xb:
            xa, xb = xb, xa
        if ya > yb:
            ya, yb = yb, ya

        # Out-of-sensor check
        if xb <= xmin_c or xa >= xmax_c or yb <= ymin_c or ya >= ymax_c:
            continue

        sqrt_m2_1: cython.double = c_sqrt(m_line * m_line + 1.0)

        # Binary-search for x-range start (replaces manual bisection)
        lo = _bisect_left(dx_v, n2, xa - eps)

        n_i: cython.double = sn_v[i]
        nx_i: cython.double = snx_v[i]
        ny_i: cython.double = sny_v[i]
        sumg_i: cython.double = ssumg_v[i]

        count = 0
        for j in range(lo, n2):
            xj: cython.double = dx_v[j]
            if xj > xb + eps:
                break

            yj: cython.double = dy_v[j]
            if yj <= ya - eps or yj >= yb + eps:
                continue
            if xj <= xa - eps or xj >= xb + eps:
                continue

            d: cython.double = c_fabs((yj - m_line * xj - b_line) / sqrt_m2_1)
            if d >= eps:
                continue

            # Quality ratios (same logic as _quality_ratio in epi.py)
            n2_j: cython.double = tn_v[j]
            nx2_j: cython.double = tnx_v[j]
            ny2_j: cython.double = tny_v[j]
            sumg2_j: cython.double = tsumg_v[j]

            qn: cython.double = (n_i / n2_j) if n_i < n2_j else (n2_j / n_i)
            qnx: cython.double = (nx_i / nx2_j) if nx_i < nx2_j else (nx2_j / nx_i)
            qny: cython.double = (ny_i / ny2_j) if ny_i < ny2_j else (ny2_j / ny_i)
            qsumg: cython.double = (sumg_i / sumg2_j) if sumg_i < sumg2_j else (sumg2_j / sumg_i)

            if qn < cn or qnx < cnx or qny < cny or qsumg <= csumg:
                continue

            corr: cython.double = (4.0 * qsumg + 2.0 * qn + qnx + qny) * (sumg_i + sumg2_j)
            if lim >= 0 and count >= lim:
                # Full: this one replaces the worst kept one if it is better
                # by corr/dist (lower distance to the line wins); ties keep
                # the earlier one. See set_candidate_limit.
                over = True
                worst = start
                q_worst = _cand_quality(corr_v[start], dist_v[start])
                for k in range(start + 1, start + count):
                    q = _cand_quality(corr_v[k], dist_v[k])
                    if q < q_worst:
                        q_worst = q
                        worst = k
                if _cand_quality(corr, d) > q_worst:
                    p2_v[worst] = j
                    corr_v[worst] = corr
                    dist_v[worst] = d
                continue
            if pos == cap:
                cap *= 2
                p2_np = np.concatenate([p2_np, np.empty_like(p2_np)])
                corr_np = np.concatenate([corr_np, np.empty_like(corr_np)])
                dist_np = np.concatenate([dist_np, np.empty_like(dist_np)])
                p2_v = p2_np
                corr_v = corr_np
                dist_v = dist_np
            p2_v[pos] = j
            corr_v[pos] = corr
            dist_v[pos] = d
            pos += 1
            count += 1

        if over:
            # back to x order, the order the matchers visit candidates in
            order = np.argsort(p2_np[start:pos], kind="stable")
            p2_np[start:pos] = p2_np[start:pos][order]
            corr_np[start:pos] = corr_np[start:pos][order]
            dist_np[start:pos] = dist_np[start:pos][order]
        n_arr[i1, i2, i] = count

    return off_np, p2_np[:pos], corr_np[:pos], dist_np[:pos]


# ---------------------------------------------------------------------------
# Build all pairwise adjacency arrays
# ---------------------------------------------------------------------------


@cython.ccall
@cython.locals(num_cams=cython.int, i1=cython.int, i2=cython.int)
def match_pairs(p1_arr, n_arr, off_arr, corrected, frm, vpar, cpar, calib):
    """Build pairwise adjacency for all camera pairs.

    Args:
        p1_arr, n_arr, off_arr: per-target arrays (from allocate_adjacency_arrays);
            n_arr and off_arr are filled here.
        corrected: per-camera x-sorted Coord2d arrays.
        frm: Frame object with targets and num_targets.
        vpar: VolumePar.
        cpar: ControlPar.
        calib: list of Calibration objects.

    Returns:
        (p2_arr, corr_arr, dist_arr): the candidates of all pairs, flat; those of
        target i of camera c1 in camera c2 start at off_arr[c1, c2, i].
    """
    num_cams = cpar.num_cams

    pairs = [(i1, i2) for i1 in range(num_cams - 1) for i2 in range(i1 + 1, num_cams)]
    found = {}

    if len(pairs) <= 1:
        # Sequential for 2 cameras
        for i1, i2 in pairs:
            found[i1, i2] = _build_adjacency_for_pair(
                i1, i2, n_arr, corrected, frm, vpar, cpar, calib
            )
        return _join_pairs(pairs, found, off_arr)

    # Multi-threaded: each camera pair is independent. Uses the shared,
    # process-wide pool (openptv2.thread_pool) instead of opening a fresh
    # ThreadPoolExecutor here -- this runs once per frame, and a fresh pool
    # per frame measured at ~22% of wall time in a profiled batch run purely
    # in thread create/teardown, not in the work itself.
    from concurrent.futures import as_completed, wait

    from openptv2.thread_pool import get_executor

    pool = get_executor()
    futures = {
        pool.submit(
            _build_adjacency_for_pair, i1, i2, n_arr, corrected, frm, vpar, cpar, calib
        ): (i1, i2)
        for i1, i2 in pairs
    }
    try:
        for future in as_completed(futures):
            found[futures[future]] = future.result()  # propagates exceptions
    except BaseException:
        # Unlike the removed `with ThreadPoolExecutor() as pool:`, this pool
        # is shared and outlives this call, so it won't wait for stragglers
        # on its own. Cancel what hasn't started and wait for what has,
        # so nothing keeps writing into n_arr after we've raised (a caller
        # retrying or reusing it would otherwise race with them).
        for f in futures:
            f.cancel()
        wait(futures)
        raise
    return _join_pairs(pairs, found, off_arr)


def _join_pairs(pairs, found, off_arr):
    """Put the candidates of each pair one after the other, in pair order, and
    point off_arr at them."""
    total = sum(len(found[pair][1]) for pair in pairs)
    p2_arr = np.empty(total, dtype=np.int32)
    corr_arr = np.empty(total, dtype=np.float64)
    dist_arr = np.empty(total, dtype=np.float64)
    base = 0
    for i1, i2 in pairs:
        off, p2, corr, dist = found[i1, i2]
        m = len(p2)
        p2_arr[base : base + m] = p2
        corr_arr[base : base + m] = corr
        dist_arr[base : base + m] = dist
        off_arr[i1, i2, : len(off)] = off + base
        base += m
    return p2_arr, corr_arr, dist_arr


# ---------------------------------------------------------------------------
# Clique-finding — flat-array versions of the original C matching functions.
#
# All indexing like  p2_arr[off_arr[c1, c2, i] + j]  compiles to direct C pointer
# arithmetic when this module is compiled via Cython.
# ---------------------------------------------------------------------------


@cython.ccall
@cython.locals(
    matched=cython.int,
    i=cython.int,
    j=cython.int,
    k=cython.int,
    l=cython.int,
    m=cython.int,
    n=cython.int,
    o=cython.int,
    p1=cython.int,
    p2=cython.int,
    p3=cython.int,
    p4=cython.int,
    p31=cython.int,
    p41=cython.int,
    p42=cython.int,
    corr=cython.double,
)
def four_camera_matching(
    p1_arr: cython.int[:, :, :],
    n_arr: cython.int[:, :, :],
    off_arr: cython.longlong[:, :, :],
    p2_arr: cython.int[:],
    corr_arr: cython.double[:],
    dist_arr: cython.double[:],
    base_target_count: cython.int,
    accept_corr: cython.double,
    scratch_p: cython.int[:, :],
    scratch_corr: cython.double[:],
    scratch_size: cython.int,
) -> cython.int:
    """Find consistent 4-camera correspondences (quadruplets).

    Access is  p2_arr[off_arr[c1, c2, i] + j]  = direct C pointer dereference when
    compiled, versus  lists[c1][c2][i].p2[j]  = 6 Python operations before.

    Args:
        p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr: flat adjacency arrays.
        base_target_count: number of targets in camera 0.
        accept_corr: minimum acceptable correlation.
        scratch: output NTupel list.
        scratch_size: capacity of scratch.

    Returns:
        Number of cliques found.
    """
    matched = 0

    # scratch_p0 = p1_arr[0, 1, i] is the reference target in camera 0 for this i
    for i in range(base_target_count):
        p1 = p1_arr[0, 1, i]

        # Slice 1D views from 4D arrays — inner loops become 1D access (score-0)
        n_01_i: cython.int = n_arr[0, 1, i]
        n_02_i: cython.int = n_arr[0, 2, i]
        n_03_i: cython.int = n_arr[0, 3, i]
        p2_01_i: cython.int[:] = p2_arr[off_arr[0, 1, i] : off_arr[0, 1, i] + n_arr[0, 1, i]]
        c01_i: cython.double[:] = corr_arr[off_arr[0, 1, i] : off_arr[0, 1, i] + n_arr[0, 1, i]]
        d01_i: cython.double[:] = dist_arr[off_arr[0, 1, i] : off_arr[0, 1, i] + n_arr[0, 1, i]]
        p2_02_i: cython.int[:] = p2_arr[off_arr[0, 2, i] : off_arr[0, 2, i] + n_arr[0, 2, i]]
        c02_i: cython.double[:] = corr_arr[off_arr[0, 2, i] : off_arr[0, 2, i] + n_arr[0, 2, i]]
        d02_i: cython.double[:] = dist_arr[off_arr[0, 2, i] : off_arr[0, 2, i] + n_arr[0, 2, i]]
        p2_03_i: cython.int[:] = p2_arr[off_arr[0, 3, i] : off_arr[0, 3, i] + n_arr[0, 3, i]]
        c03_i: cython.double[:] = corr_arr[off_arr[0, 3, i] : off_arr[0, 3, i] + n_arr[0, 3, i]]
        d03_i: cython.double[:] = dist_arr[off_arr[0, 3, i] : off_arr[0, 3, i] + n_arr[0, 3, i]]

        for j in range(n_01_i):
            p2 = p2_01_i[j]
            c01: cython.double = c01_i[j]
            d01: cython.double = d01_i[j]

            # Rows depending only on p2 — hoisted out of the k/l loops
            n_12_p2: cython.int = n_arr[1, 2, p2]
            n_13_p2: cython.int = n_arr[1, 3, p2]
            p2_12_p2: cython.int[:] = p2_arr[off_arr[1, 2, p2] : off_arr[1, 2, p2] + n_arr[1, 2, p2]]
            c12_p2: cython.double[:] = corr_arr[off_arr[1, 2, p2] : off_arr[1, 2, p2] + n_arr[1, 2, p2]]
            d12_p2: cython.double[:] = dist_arr[off_arr[1, 2, p2] : off_arr[1, 2, p2] + n_arr[1, 2, p2]]
            p2_13_p2: cython.int[:] = p2_arr[off_arr[1, 3, p2] : off_arr[1, 3, p2] + n_arr[1, 3, p2]]
            c13_p2: cython.double[:] = corr_arr[off_arr[1, 3, p2] : off_arr[1, 3, p2] + n_arr[1, 3, p2]]
            d13_p2: cython.double[:] = dist_arr[off_arr[1, 3, p2] : off_arr[1, 3, p2] + n_arr[1, 3, p2]]

            for k in range(n_02_i):
                p3 = p2_02_i[k]
                c02: cython.double = c02_i[k]
                d02: cython.double = d02_i[k]

                # Rows depending only on p3 — hoisted out of the l loop
                n_23_p3: cython.int = n_arr[2, 3, p3]
                p2_23_p3: cython.int[:] = p2_arr[off_arr[2, 3, p3] : off_arr[2, 3, p3] + n_arr[2, 3, p3]]
                c23_p3: cython.double[:] = corr_arr[off_arr[2, 3, p3] : off_arr[2, 3, p3] + n_arr[2, 3, p3]]
                d23_p3: cython.double[:] = dist_arr[off_arr[2, 3, p3] : off_arr[2, 3, p3] + n_arr[2, 3, p3]]

                # Whether p2 and p3 match each other doesn't depend on camera 4:
                # ask before going over its candidates (liboptv 2b08c1b). A target
                # is at most once in a candidate list, so the cliques and their
                # order are the same as with this loop inside the camera-4 one.
                for m in range(n_12_p2):
                    p31 = p2_12_p2[m]
                    if p3 != p31:
                        continue

                    for target_idx in range(n_03_i):
                        p4 = p2_03_i[target_idx]
                        c03: cython.double = c03_i[target_idx]
                        d03: cython.double = d03_i[target_idx]

                        corr_partial: cython.double = c01 + c02 + c03
                        dist_partial: cython.double = d01 + d02 + d03

                        for n in range(n_13_p2):
                            p41 = p2_13_p2[n]
                            if p4 != p41:
                                continue

                            for o in range(n_23_p3):
                                p42 = p2_23_p3[o]
                                if p4 != p42:
                                    continue

                                corr = (
                                    corr_partial + c12_p2[m] + c13_p2[n] + c23_p3[o]
                                ) / (dist_partial + d12_p2[m] + d13_p2[n] + d23_p3[o])

                                if corr <= accept_corr:
                                    continue

                                scratch_p[matched, 0] = p1
                                scratch_p[matched, 1] = p2
                                scratch_p[matched, 2] = p3
                                scratch_p[matched, 3] = p4
                                scratch_corr[matched] = corr

                                matched += 1
                                if matched == scratch_size:
                                    return matched
    return matched


def _four_camera_matching_fast_py(
    p1_arr,
    n_arr,
    off_arr,
    p2_arr,
    corr_arr,
    dist_arr,
    base_target_count,
    accept_corr,
    scratch_p,
    scratch_corr,
    scratch_size,
):
    """Fast Python fallback for :func:`four_camera_matching`.

    Replaces the three innermost O(MAXCAND) linear scans with O(1)
    dict lookups by precomputing candidate-index maps for each target.
    In interpreted (non-compiled) mode this is typically 50–200× faster
    than the typed-memoryview version when MAXCAND > 2.

    The function signature and semantics are identical to
    :func:`four_camera_matching`.
    """
    n_arr_np = np.asarray(n_arr)
    off_np = np.asarray(off_arr)
    p2_np = np.asarray(p2_arr)
    corr_np = np.asarray(corr_arr)
    dist_np = np.asarray(dist_arr)

    # Precompute candidate-index dicts for the three "cross" pairs:
    #   lookup12[p2] → {p3: m}   (cam1→cam2, where m is index into cands)
    #   lookup13[p2] → {p4: m}
    #   lookup23[p3] → {p4: o}
    max_t = n_arr_np.shape[2]
    lookup12 = [None] * max_t
    lookup13 = [None] * max_t
    lookup23 = [None] * max_t

    for p in range(max_t):
        n12 = int(n_arr_np[1, 2, p])
        lookup12[p] = {int(p2_np[off_np[1, 2, p] + m]): m for m in range(n12)}
        n13 = int(n_arr_np[1, 3, p])
        lookup13[p] = {int(p2_np[off_np[1, 3, p] + m]): m for m in range(n13)}
        n23 = int(n_arr_np[2, 3, p])
        lookup23[p] = {int(p2_np[off_np[2, 3, p] + o]): o for o in range(n23)}

    p1_np = np.asarray(p1_arr)
    matched = 0

    for i in range(base_target_count):
        p1 = int(p1_np[0, 1, i])

        n01 = int(n_arr_np[0, 1, i])
        n02 = int(n_arr_np[0, 2, i])
        n03 = int(n_arr_np[0, 3, i])

        for j in range(n01):
            p2 = int(p2_np[off_np[0, 1, i] + j])
            c01 = corr_np[off_np[0, 1, i] + j]
            d01 = dist_np[off_np[0, 1, i] + j]

            lk12 = lookup12[p2]
            lk13 = lookup13[p2]

            for k in range(n02):
                p3 = int(p2_np[off_np[0, 2, i] + k])
                c02 = corr_np[off_np[0, 2, i] + k]
                d02 = dist_np[off_np[0, 2, i] + k]

                m = lk12.get(p3)
                if m is None:
                    continue

                c12 = corr_np[off_np[1, 2, p2] + m]
                d12 = dist_np[off_np[1, 2, p2] + m]

                lk23 = lookup23[p3]

                for target_idx in range(n03):
                    p4 = int(p2_np[off_np[0, 3, i] + target_idx])
                    c03 = corr_np[off_np[0, 3, i] + target_idx]
                    d03 = dist_np[off_np[0, 3, i] + target_idx]

                    n = lk13.get(p4)
                    if n is None:
                        continue

                    o = lk23.get(p4)
                    if o is None:
                        continue

                    c13 = corr_np[off_np[1, 3, p2] + n]
                    d13 = dist_np[off_np[1, 3, p2] + n]
                    c23 = corr_np[off_np[2, 3, p3] + o]
                    d23 = dist_np[off_np[2, 3, p3] + o]

                    total_dist = d01 + d02 + d03 + d12 + d13 + d23
                    corr = (c01 + c02 + c03 + c12 + c13 + c23) / total_dist if total_dist != 0.0 else float("inf")

                    if corr <= accept_corr:
                        continue

                    scratch_p[matched, 0] = p1
                    scratch_p[matched, 1] = p2
                    scratch_p[matched, 2] = p3
                    scratch_p[matched, 3] = p4
                    scratch_corr[matched] = corr

                    matched += 1
                    if matched == scratch_size:
                        return matched

    return matched


@cython.ccall
@cython.locals(
    matched=cython.int,
    i1=cython.int,
    i2=cython.int,
    i3=cython.int,
    i=cython.int,
    j=cython.int,
    k=cython.int,
    m_idx=cython.int,
    nc=cython.int,
    p1=cython.int,
    p2=cython.int,
    p3=cython.int,
    corr=cython.double,
)
def three_camera_matching(
    p1_arr: cython.int[:, :, :],
    n_arr: cython.int[:, :, :],
    off_arr: cython.longlong[:, :, :],
    p2_arr: cython.int[:],
    corr_arr: cython.double[:],
    dist_arr: cython.double[:],
    num_cams: cython.int,
    target_counts,
    accept_corr: cython.double,
    scratch_p: cython.int[:, :],
    scratch_corr: cython.double[:],
    scratch_size: cython.int,
    tusage: cython.int[:, :],
) -> cython.int:
    """Find consistent 3-camera correspondences (triplets)."""
    matched = 0
    n_slots: cython.int = tusage.shape[1]
    tc = np.asarray(target_counts, dtype=np.int32)

    for i1 in range(num_cams - 2):
        for i in range(tc[i1]):
            for i2 in range(i1 + 1, num_cams - 1):
                p1 = p1_arr[i1, i2, i]
                if p1 >= n_slots or tusage[i1, p1] > 0:
                    continue

                # 1D views for (i1, i2, i) row
                n_i1i2_i: cython.int = n_arr[i1, i2, i]
                p2_i1i2_i: cython.int[:] = p2_arr[off_arr[i1, i2, i] : off_arr[i1, i2, i] + n_arr[i1, i2, i]]
                c_i1i2_i: cython.double[:] = corr_arr[off_arr[i1, i2, i] : off_arr[i1, i2, i] + n_arr[i1, i2, i]]
                d_i1i2_i: cython.double[:] = dist_arr[off_arr[i1, i2, i] : off_arr[i1, i2, i] + n_arr[i1, i2, i]]

                for j in range(n_i1i2_i):
                    p2 = p2_i1i2_i[j]
                    if p2 >= n_slots or tusage[i2, p2] > 0:
                        continue

                    c12: cython.double = c_i1i2_i[j]
                    d12: cython.double = d_i1i2_i[j]

                    for i3 in range(i2 + 1, num_cams):
                        # 1D views for (i1, i3, i) row
                        n_i1i3_i: cython.int = n_arr[i1, i3, i]
                        p2_i1i3_i: cython.int[:] = p2_arr[off_arr[i1, i3, i] : off_arr[i1, i3, i] + n_arr[i1, i3, i]]
                        c_i1i3_i: cython.double[:] = corr_arr[off_arr[i1, i3, i] : off_arr[i1, i3, i] + n_arr[i1, i3, i]]
                        d_i1i3_i: cython.double[:] = dist_arr[off_arr[i1, i3, i] : off_arr[i1, i3, i] + n_arr[i1, i3, i]]

                        # 1D views for (i2, i3, p2) row — invariant over k
                        n_i2i3_p2: cython.int = n_arr[i2, i3, p2]
                        p2_i2i3_p2: cython.int[:] = p2_arr[off_arr[i2, i3, p2] : off_arr[i2, i3, p2] + n_arr[i2, i3, p2]]
                        c_i2i3_p2: cython.double[:] = corr_arr[off_arr[i2, i3, p2] : off_arr[i2, i3, p2] + n_arr[i2, i3, p2]]
                        d_i2i3_p2: cython.double[:] = dist_arr[off_arr[i2, i3, p2] : off_arr[i2, i3, p2] + n_arr[i2, i3, p2]]

                        for k in range(n_i1i3_i):
                            p3 = p2_i1i3_i[k]
                            if p3 >= n_slots or tusage[i3, p3] > 0:
                                continue

                            c13: cython.double = c_i1i3_i[k]
                            d13: cython.double = d_i1i3_i[k]
                            corr_partial: cython.double = c12 + c13
                            dist_partial: cython.double = d12 + d13

                            for m_idx in range(n_i2i3_p2):
                                if p3 != p2_i2i3_p2[m_idx]:
                                    continue

                                corr = (
                                    corr_partial + c_i2i3_p2[m_idx]
                                ) / (dist_partial + d_i2i3_p2[m_idx])

                                if corr <= accept_corr:
                                    continue

                                for nc in range(num_cams):
                                    scratch_p[matched, nc] = -2

                                scratch_p[matched, i1] = p1
                                scratch_p[matched, i2] = p2
                                scratch_p[matched, i3] = p3
                                scratch_corr[matched] = corr

                                matched += 1
                                if matched == scratch_size:
                                    return matched
    return matched


@cython.ccall
@cython.locals(
    matched=cython.int,
    i1=cython.int,
    i2=cython.int,
    i=cython.int,
    nc=cython.int,
    p1=cython.int,
    p2=cython.int,
    corr=cython.double,
)
def consistent_pair_matching(
    p1_arr: cython.int[:, :, :],
    n_arr: cython.int[:, :, :],
    off_arr: cython.longlong[:, :, :],
    p2_arr: cython.int[:],
    corr_arr: cython.double[:],
    dist_arr: cython.double[:],
    num_cams: cython.int,
    target_counts,
    accept_corr: cython.double,
    scratch_p: cython.int[:, :],
    scratch_corr: cython.double[:],
    scratch_size: cython.int,
    tusage: cython.int[:, :],
) -> cython.int:
    """Find unambiguous 2-camera pairs."""
    matched = 0
    n_slots: cython.int = tusage.shape[1]
    tc = np.asarray(target_counts, dtype=np.int32)

    for i1 in range(num_cams - 1):
        for i2 in range(i1 + 1, num_cams):
            for i in range(tc[i1]):
                p1 = p1_arr[i1, i2, i]
                if p1 >= n_slots or tusage[i1, p1] > 0:
                    continue

                if n_arr[i1, i2, i] != 1:
                    continue

                # 1D view for (i1, i2, i) row — avoid 4D strided access
                p2_row: cython.int[:] = p2_arr[off_arr[i1, i2, i] : off_arr[i1, i2, i] + n_arr[i1, i2, i]]
                c_row: cython.double[:] = corr_arr[off_arr[i1, i2, i] : off_arr[i1, i2, i] + n_arr[i1, i2, i]]
                d_row: cython.double[:] = dist_arr[off_arr[i1, i2, i] : off_arr[i1, i2, i] + n_arr[i1, i2, i]]
                p2 = p2_row[0]
                if p2 >= n_slots or tusage[i2, p2] > 0:
                    continue

                corr = c_row[0] / d_row[0]
                if corr <= accept_corr:
                    continue

                for nc in range(num_cams):
                    scratch_p[matched, nc] = -2

                scratch_p[matched, i1] = p1
                scratch_p[matched, i2] = p2
                scratch_corr[matched] = corr

                matched += 1
                if matched == scratch_size:
                    return matched
    return matched


# ---------------------------------------------------------------------------
# Candidate sorting (still uses .corr attribute on NTupel — not on hot path)
# ---------------------------------------------------------------------------


@cython.ccall
@cython.locals(
    taken=cython.int,
    cam=cython.int,
    tnum=cython.int,
    has_used=cython.bint,
)
def take_best_candidates(
    src_p: cython.int[:, :],
    src_corr: cython.double[:],
    dst_p: cython.int[:, :],
    dst_corr: cython.double[:],
    num_cams: cython.int,
    num_cands: cython.int,
    tusage: cython.int[:, :],
    dst_offset: cython.int,
) -> cython.int:
    """Take candidates by descending correlation, skipping used targets."""
    # same order as np.argsort(...)[::-1] (ties included), as a typed contiguous array: no Python-object indexing per candidate
    order: cython.longlong[:] = np.ascontiguousarray(
        np.argsort(src_corr[:num_cands])[::-1], dtype=np.int64
    )

    taken = 0

    for idx in range(num_cands):
        cand: cython.int = order[idx]
        has_used = False
        for cam in range(num_cams):
            tnum = src_p[cand, cam]
            if tnum > -1 and tusage[cam, tnum] > 0:
                has_used = True
                break

        if has_used:
            continue

        for cam in range(num_cams):
            tnum = src_p[cand, cam]
            if tnum > -1:
                tusage[cam, tnum] += 1

        for cam in range(num_cams):
            dst_p[dst_offset + taken, cam] = src_p[cand, cam]
        dst_corr[dst_offset + taken] = src_corr[cand]
        taken += 1
    return taken


# ---------------------------------------------------------------------------
# Coordinate correction (per-camera pixel→metric→flat, x-sorted)
# ---------------------------------------------------------------------------


def _correct_one_camera(cam, frm, calib, cpar, tol):
    """Process a single camera (module-level for pickling)."""
    from .epi import Coord2d
    from .trafo import dist_to_flat, pixel_to_metric

    cam_coords = []
    for part in range(frm.num_targets[cam]):
        t = frm.targets[cam][part]
        xm, ym = pixel_to_metric(t.x, t.y, cpar)

        ap = calib[cam].added_par
        ip = calib[cam].int_par
        fx, fy = dist_to_flat(
            xm,
            ym,
            ip.xh,
            ip.yh,
            ap.k1,
            ap.k2,
            ap.k3,
            ap.p1,
            ap.p2,
            ap.scx,
            ap.she,
            tol,
        )

        cam_coords.append(Coord2d(pnr=t.pnr, x=fx, y=fy))

    cam_coords.sort(key=operator.attrgetter("x"))
    return cam_coords


@cython.ccall
@cython.locals(num_cams=cython.int)
def correct_frame(frm, calib, cpar, tol):
    """Pixel → metric → flat coordinates, x-sorted per camera.

    Args:
        frm: Frame object.
        calib: list of Calibration objects.
        cpar: ControlPar.
        tol: tolerance for iterative flattening.

    Returns:
        list of lists of Coord2d, one per camera, x-sorted.
    """
    num_cams = cpar.num_cams

    if num_cams <= 1:
        corrected = []
        for cam in range(num_cams):
            corrected.append(_correct_one_camera(cam, frm, calib, cpar, tol))
        return corrected

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=num_cams) as pool:
        futures = [
            pool.submit(_correct_one_camera, cam, frm, calib, cpar, tol)
            for cam in range(num_cams)
        ]
        corrected = [f.result() for f in futures]
    return corrected


# ---------------------------------------------------------------------------
# Candidate buffer that grows
# ---------------------------------------------------------------------------


def _stage_four(p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, base_target_count, accept_corr, scratch_p, scratch_corr, scratch_size):
    """Python-level entry of the 4-camera stage (the ``ccall`` functions cannot be passed around as objects)."""
    fcm = four_camera_matching if cython.compiled else _four_camera_matching_fast_py
    return fcm(
        p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, base_target_count, accept_corr, scratch_p, scratch_corr, scratch_size
    )


def _stage_three(
    p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, num_cams, target_counts, accept_corr, scratch_p, scratch_corr,
    scratch_size, tusage,
):
    """Python-level entry of the 3-camera stage."""
    return three_camera_matching(
        p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, num_cams, target_counts, accept_corr, scratch_p, scratch_corr,
        scratch_size, tusage,
    )


def _stage_pair(
    p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, num_cams, target_counts, accept_corr, scratch_p, scratch_corr,
    scratch_size, tusage,
):
    """Python-level entry of the 2-camera stage."""
    return consistent_pair_matching(
        p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, num_cams, target_counts, accept_corr, scratch_p, scratch_corr,
        scratch_size, tusage,
    )


def _bound_quads(n_arr, target_counts):
    """Upper bound on the 4-camera candidates: a quad needs a candidate in each of cameras 2-4 for its camera-1 target."""
    t0 = int(target_counts[0])
    n = np.asarray(n_arr)
    return int(np.sum(n[0, 1, :t0].astype(np.int64) * n[0, 2, :t0] * n[0, 3, :t0]))


def _bound_triplets(n_arr, target_counts, num_cams):
    """Upper bound on the 3-camera candidates: every camera triple (a < b < c) and target of camera a."""
    n = np.asarray(n_arr)
    total = 0
    for a in range(num_cams - 2):
        t = int(target_counts[a])
        for b in range(a + 1, num_cams - 1):
            for c in range(b + 1, num_cams):
                total += int(np.sum(n[a, b, :t].astype(np.int64) * n[a, c, :t]))
    return total


def _bound_pairs(n_arr, target_counts, num_cams):
    """Upper bound on the 2-camera candidates: every camera pair and target of its first camera."""
    n = np.asarray(n_arr)
    total = 0
    for a in range(num_cams - 1):
        t = int(target_counts[a])
        for b in range(a + 1, num_cams):
            total += int(np.sum(n[a, b, :t].astype(np.int64)))
    return total


def _progress_four(scratch_p, scratch_size, target_counts, num_cams):
    """Share of the camera-1 targets a full 4-camera buffer has been through (its last row names the target)."""
    last = int(scratch_p[scratch_size - 1, 0])
    return (last + 0.5) / max(int(target_counts[0]), 1)


def _progress_three(scratch_p, scratch_size, target_counts, num_cams):
    """Same for the 3-camera stage, which visits the targets of camera a for a = 0 .. num_cams - 3 in turn."""
    row = np.asarray(scratch_p[scratch_size - 1])
    a = int(np.flatnonzero(row >= 0)[0])
    done = sum(int(target_counts[k]) for k in range(a)) + int(row[a]) + 0.5
    total = sum(int(target_counts[k]) for k in range(num_cams - 2))
    return done / max(total, 1)


def _progress_pair(scratch_p, scratch_size, target_counts, num_cams):
    """Same for the 2-camera stage, which visits the targets of camera a once for every partner camera b > a."""
    row = np.asarray(scratch_p[scratch_size - 1])
    hit = np.flatnonzero(row >= 0)
    a, b = int(hit[0]), int(hit[1])
    done = total = 0.0
    for x in range(num_cams - 1):
        for y in range(x + 1, num_cams):
            if (x, y) < (a, b):
                done += int(target_counts[x])
            total += int(target_counts[x])
    done += int(row[a]) + 0.5
    return done / max(total, 1)


_wide_band_warned = False


def _warn_wide_band(name, candidates, n_targets):
    """Warn once per process that a stage found far more candidates than targets (an over-wide epipolar band)."""
    global _wide_band_warned
    if _wide_band_warned or candidates < WARN_CANDIDATES_ABS:
        return
    if candidates < WARN_CANDIDATES_PER_TARGET * max(int(n_targets), 1):
        return
    import warnings

    _wide_band_warned = True
    warnings.warn(
        f"{name}: {candidates} candidate matches for {int(n_targets)} targets "
        f"({candidates / max(int(n_targets), 1):.0f} per target; about 0.5 is normal). The epipolar band "
        "(criteria eps0) is probably too wide for this data: the result is complete (the candidate buffer grew) but "
        "most candidates are false and matching is slow. Narrowing the band speeds it up and removes ghosts.",
        RuntimeWarning,
        stacklevel=3,
    )


def _run_matching_stage(
    stage,
    args_before,
    args_after,
    scratch_p,
    scratch_corr,
    scratch_size,
    num_cams,
    name,
    bound=None,
    progress=None,
    n_targets=0,
):
    """Run one matching stage (``four_camera_matching`` and friends) and give it room.

    A stage writes its candidate matches into ``scratch_p`` / ``scratch_corr`` and stops the moment they are full.
    Targets are visited in the order of camera 1, so a full buffer silently loses every candidate of the targets that
    come last. Here a stage that fills its buffer is run again on a larger one, up to ``MAX_CANDIDATE_ROWS``; at the
    cap the rest is dropped and a RuntimeWarning says so.

    How much larger: at least twice; when ``progress(scratch_p, scratch_size)`` gives the share of the work done when
    the buffer filled, the size the whole stage is projected to need (with ``GROWTH_MARGIN``, at most
    ``MAX_GROWTH_PER_STEP`` times the old size), so a very full stage is not run once per doubling; never beyond
    ``bound`` + 1, the number of rows the stage could possibly write (computed from the candidate counts).

    The stage is called ``stage(*args_before, scratch_p, scratch_corr, scratch_size, *args_after)``. Returns
    ``(matched, scratch_p, scratch_corr, scratch_size)``; the buffers returned are the ones to use afterwards.
    """
    while True:
        matched = stage(*args_before, scratch_p, scratch_corr, scratch_size, *args_after)
        if matched < scratch_size:
            _warn_wide_band(name, matched, n_targets)
            return matched, scratch_p, scratch_corr, scratch_size
        if scratch_size >= MAX_CANDIDATE_ROWS:
            import warnings

            warnings.warn(
                f"{name}: the candidate buffer reached its cap of {MAX_CANDIDATE_ROWS} rows; the candidates of the "
                "targets visited last are dropped, so particles at the end of the camera-1 order are not matched. "
                "Narrow the epipolar band (criteria eps0) or thin out the detections.",
                RuntimeWarning,
                stacklevel=3,
            )
            return matched, scratch_p, scratch_corr, scratch_size
        new_size = 2 * scratch_size
        if progress is not None:
            frac = progress(scratch_p, scratch_size)
            if 0.0 < frac < 1.0:
                projected = int(scratch_size / frac * GROWTH_MARGIN) + 1
                new_size = max(new_size, min(projected, MAX_GROWTH_PER_STEP * scratch_size))
        new_size = min(new_size, MAX_CANDIDATE_ROWS)
        if bound is not None and scratch_size <= bound:
            new_size = min(new_size, bound + 1)           # a stage cannot write more rows than its bound
        scratch_size = new_size
        scratch_p = np.full((scratch_size, num_cams), -1, dtype=np.int32)
        scratch_corr = np.zeros(scratch_size, dtype=np.float64)


# ---------------------------------------------------------------------------
# Candidate-saturation diagnostics
# ---------------------------------------------------------------------------

_saturation_warned = False


def _warn_candidate_saturation(n_arr, calib, cpar):
    """Warn once if epipolar candidate lists reached the candidate limit.

    Saturation means some targets collect the maximum number of epipolar
    candidates, which makes the clique search combinatorially expensive and
    the matching unreliable. The usual cause is an over-fitted distortion
    model whose undistortion folds image-edge coordinates on top of the
    central ones.
    """
    global _saturation_warned
    if _saturation_warned:
        return
    limit = _candidate_limit if _candidate_limit is not None else MAXCAND
    n = np.asarray(n_arr)
    saturated = int((n >= limit).sum())
    if saturated == 0:
        return

    from .trafo import radial_distortion_folds

    r_max = 0.5 * float(np.hypot(cpar.imx * cpar.pix_x, cpar.imy * cpar.pix_y))
    folding = []
    for cam, cal in enumerate(calib):
        r_fold = radial_distortion_folds(cal.added_par, r_max)
        if r_fold is not None:
            folding.append(f"cam{cam + 1} (folds at r={r_fold:.2f} mm)")

    msg = (
        f"{saturated} epipolar candidate lists reached {limit} candidates"
        + (" (the limit; the best by corr/dist are kept)" if _candidate_limit is not None else "")
        + "; correspondence matching will be slow and unreliable. This usually "
        "indicates an over-fitted distortion model (.addpar)."
    )
    if folding:
        msg += (
            " Radial distortion is non-monotonic within the sensor "
            f"(half-diagonal {r_max:.2f} mm) for: {', '.join(folding)}. "
            "Re-calibrate these cameras with fewer additional parameters "
            "(e.g. k1 only) or with calibration targets covering the image "
            "corners."
        )
    else:
        msg += (
            " Consider re-calibrating with fewer additional parameters or "
            "reducing the epipolar band width (eps0)."
        )
    import warnings

    warnings.warn(msg, RuntimeWarning, stacklevel=3)
    _saturation_warned = True


# ---------------------------------------------------------------------------
# Main correspondence pipeline
# ---------------------------------------------------------------------------


@cython.ccall
@cython.locals(
    num_cams=cython.int,
    i=cython.int,
    j=cython.int,
    k=cython.int,
    p1=cython.int,
    con0_size=cython.int,
)
def correspondences(frm, corrected, vpar, cpar, calib):
    """Full correspondence matching pipeline.

    Args:
        frm: Frame object.
        corrected: per-camera x-sorted Coord2d arrays (from correct_frame).
        vpar: VolumePar.
        cpar: ControlPar.
        calib: list of Calibration objects.

    Returns:
        (con, match_counts) where con is the list of NTupel correspondences
        and match_counts is [quads, trips, pairs, total].
    """
    num_cams = cpar.num_cams
    con0_size = num_cams * CANDIDATE_ROWS_PER_CAM
    # target-usage table and result list are sized from the data, never below NMAX: more than NMAX targets in a
    # camera used to index past the table (and every target from NMAX on was skipped)
    n_slots = max(NMAX, int(max(frm.num_targets[:num_cams])) if num_cams else 0)
    con_size = num_cams * n_slots

    # Flat scratch arrays — 98× faster than [NTupel() for _ in range(con0_size)]
    con0_p: cython.int[:, :] = np.full((con0_size, num_cams), -1, dtype=np.int32)
    con0_corr: cython.double[:] = np.zeros(con0_size, dtype=np.float64)
    con_p: cython.int[:, :] = np.full((con_size, num_cams), -1, dtype=np.int32)
    con_corr: cython.double[:] = np.zeros(con_size, dtype=np.float64)
    tusage: cython.int[:, :] = np.zeros((num_cams, n_slots), dtype=np.int32)

    # Allocate flat adjacency arrays
    p1_arr, n_arr, off_arr = allocate_adjacency_arrays(num_cams, frm.num_targets)

    match_counts = [0, 0, 0, 0]

    # Build adjacency
    p2_arr, corr_arr, dist_arr = match_pairs(
        p1_arr, n_arr, off_arr, corrected, frm, vpar, cpar, calib
    )
    _warn_candidate_saturation(n_arr, calib, cpar)

    # 4-camera cliques
    if num_cams == 4:
        match0: cython.int
        match0, con0_p, con0_corr, con0_size = _run_matching_stage(
            _stage_four,
            (p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, frm.num_targets[0], vpar.corrmin),
            (),
            con0_p,
            con0_corr,
            con0_size,
            num_cams,
            "four-camera matching",
            bound=_bound_quads(n_arr, frm.num_targets),
            progress=partial(_progress_four, target_counts=frm.num_targets, num_cams=num_cams),
            n_targets=frm.num_targets[0],
        )
        match_counts[0] = take_best_candidates(
            con0_p, con0_corr, con_p, con_corr, num_cams, match0, tusage, 0
        )
        match_counts[3] += match_counts[0]

    # 3-camera cliques
    if (num_cams == 4 and cpar.allCam_flag == 0) or num_cams == 3:
        match0, con0_p, con0_corr, con0_size = _run_matching_stage(
            _stage_three,
            (p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, num_cams, frm.num_targets, vpar.corrmin),
            (tusage,),
            con0_p,
            con0_corr,
            con0_size,
            num_cams,
            "three-camera matching",
            bound=_bound_triplets(n_arr, frm.num_targets, num_cams),
            progress=partial(_progress_three, target_counts=frm.num_targets, num_cams=num_cams),
            n_targets=max(frm.num_targets[:num_cams]),
        )
        match_counts[1] = take_best_candidates(
            con0_p,
            con0_corr,
            con_p,
            con_corr,
            num_cams,
            match0,
            tusage,
            match_counts[3],
        )
        match_counts[3] += match_counts[1]

    # 2-camera pairs: default off (ptv.pair_flag=False); allcam_flag wins
    # over pair_flag; 2-cam rigs always allow pairs (pairs ARE all cams).
    from openptv2.algorithms.parameters import pairs_allowed

    if pairs_allowed(num_cams, cpar.allCam_flag, getattr(cpar, "pair_flag", 0)):
        match0, con0_p, con0_corr, con0_size = _run_matching_stage(
            _stage_pair,
            (p1_arr, n_arr, off_arr, p2_arr, corr_arr, dist_arr, num_cams, frm.num_targets, vpar.corrmin),
            (tusage,),
            con0_p,
            con0_corr,
            con0_size,
            num_cams,
            "two-camera matching",
            bound=_bound_pairs(n_arr, frm.num_targets, num_cams),
            progress=partial(_progress_pair, target_counts=frm.num_targets, num_cams=num_cams),
            n_targets=max(frm.num_targets[:num_cams]),
        )
        match_counts[2] = take_best_candidates(
            con0_p,
            con0_corr,
            con_p,
            con_corr,
            num_cams,
            match0,
            tusage,
            match_counts[3],
        )
        match_counts[3] += match_counts[2]

    # Update target track numbers
    total: cython.int = match_counts[3]
    for i in range(total):
        for j in range(num_cams):
            if con_p[i, j] < 0:
                continue
            p1 = corrected[j][con_p[i, j]].pnr
            if p1 > -1 and p1 < 1202590843:
                frm.targets[j][p1].tnr = i

    # Reconstruct NTupel list only for the matched entries (minimal allocation)
    con = [
        NTupel(p=[con_p[i, c] for c in range(num_cams)], corr=con_corr[i])
        for i in range(total)
    ]
    return con, match_counts


def is_compiled() -> bool:
    """Return whether this module is compiled to C."""
    return cython.compiled
