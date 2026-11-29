"""Compiled kernel for the spatial consensus: the median velocity and the spread of the neighbours of every query point.

For each query point, the reference points within ``radius`` (distance <= radius, the query's own track included when it is a
reference) are found on a regular grid of cell size ``radius`` and the per-component median velocity and the median
distance of the neighbours' velocities from it (the MAD, as a vector norm) are written out.  The same numbers as
``scipy.spatial.cKDTree.query_ball_point`` followed by ``numpy.median``; no Python objects are created per query.
"""

import cython
import numpy as np

COMPILED: bool = cython.compiled

if cython.compiled:
    from cython.cimports.libc.math import floor as c_floor
    from cython.cimports.libc.math import sqrt as c_sqrt
else:
    from math import floor as c_floor
    from math import sqrt as c_sqrt


@cython.cfunc
@cython.inline
@cython.boundscheck(False)
@cython.wraparound(False)
def _median_inplace(a: cython.double[::1], n: cython.int) -> cython.double:
    """Median of a[0:n] by quickselect (reorders a in place; no full sort)."""
    k: cython.int = n // 2
    lo: cython.int = 0
    hi: cython.int = n - 1
    i: cython.int
    j: cython.int
    pivot: cython.double
    t: cython.double
    while lo < hi:
        pivot = a[(lo + hi) // 2]
        i = lo
        j = hi
        while i <= j:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i <= j:
                t = a[i]
                a[i] = a[j]
                a[j] = t
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            break
    upper: cython.double = a[k]
    if n % 2 == 1:
        return upper
    lower: cython.double = a[0]
    for i in range(1, k):  # a[0:k] holds the k smallest values
        if a[i] > lower:
            lower = a[i]
    return 0.5 * (lower + upper)


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def local_median_mad(
    pos: cython.double[:, ::1],
    vel: cython.double[:, ::1],
    query: cython.double[:, ::1],
    radius: cython.double,
    min_neighbors: cython.int,
    out_v: cython.double[:, ::1],
    out_disp: cython.double[::1],
    out_valid: cython.uchar[::1],
) -> cython.void:
    """Fill ``out_v`` (M, 3), ``out_disp`` (M,) and ``out_valid`` (M,) for the M query points."""
    n: cython.int = pos.shape[0]
    m: cython.int = query.shape[0]
    r2: cython.double = radius * radius
    cell: cython.double = radius
    k: cython.int
    d: cython.int
    i: cython.int
    q: cython.int
    lo = np.empty(3)
    hi = np.empty(3)
    lo_v: cython.double[::1] = lo
    hi_v: cython.double[::1] = hi
    for d in range(3):
        lo_v[d] = pos[0, d]
        hi_v[d] = pos[0, d]
    for i in range(n):
        for d in range(3):
            if pos[i, d] < lo_v[d]:
                lo_v[d] = pos[i, d]
            if pos[i, d] > hi_v[d]:
                hi_v[d] = pos[i, d]
    # at most about four million cells: a larger volume gets larger cells (the search then looks at a few more points)
    while True:
        nx_f: cython.double = c_floor((hi_v[0] - lo_v[0]) / cell) + 1.0
        ny_f: cython.double = c_floor((hi_v[1] - lo_v[1]) / cell) + 1.0
        nz_f: cython.double = c_floor((hi_v[2] - lo_v[2]) / cell) + 1.0
        if nx_f * ny_f * nz_f <= 4.0e6:
            break
        cell *= 1.5
    nx: cython.int = cython.cast(cython.int, nx_f)
    ny: cython.int = cython.cast(cython.int, ny_f)
    nz: cython.int = cython.cast(cython.int, nz_f)
    # counting sort of the reference points into cells
    cid_arr = np.empty(n, dtype=np.int32)
    cid: cython.int[::1] = cid_arr
    start_arr = np.zeros(nx * ny * nz + 1, dtype=np.int32)
    start: cython.int[::1] = start_arr
    cx: cython.int
    cy: cython.int
    cz: cython.int
    for i in range(n):
        cx = cython.cast(cython.int, c_floor((pos[i, 0] - lo_v[0]) / cell))
        cy = cython.cast(cython.int, c_floor((pos[i, 1] - lo_v[1]) / cell))
        cz = cython.cast(cython.int, c_floor((pos[i, 2] - lo_v[2]) / cell))
        cid[i] = (cx * ny + cy) * nz + cz
        start[cid[i] + 1] += 1
    for k in range(nx * ny * nz):
        start[k + 1] += start[k]
    fill_arr = start_arr[:-1].copy()
    fill: cython.int[::1] = fill_arr
    order_arr = np.empty(n, dtype=np.int32)
    order: cython.int[::1] = order_arr
    for i in range(n):
        order[fill[cid[i]]] = i
        fill[cid[i]] += 1

    buf_arr = np.empty(n, dtype=np.int32)
    buf: cython.int[::1] = buf_arr
    tmp_arr = np.empty(n)
    tmp: cython.double[::1] = tmp_arr
    fx: cython.double
    fy: cython.double
    fz: cython.double
    x0: cython.int
    y0: cython.int
    z0: cython.int
    ix: cython.int
    iy: cython.int
    iz: cython.int
    p: cython.int
    cnt: cython.int
    dx: cython.double
    dy: cython.double
    dz: cython.double
    s: cython.double
    for q in range(m):
        out_valid[q] = 0
        fx = c_floor((query[q, 0] - lo_v[0]) / cell)
        fy = c_floor((query[q, 1] - lo_v[1]) / cell)
        fz = c_floor((query[q, 2] - lo_v[2]) / cell)
        if fx < -1.0 or fy < -1.0 or fz < -1.0 or fx > nx or fy > ny or fz > nz:
            continue  # farther than one cell from every reference point
        x0 = cython.cast(cython.int, fx)
        y0 = cython.cast(cython.int, fy)
        z0 = cython.cast(cython.int, fz)
        cnt = 0
        for ix in range(max(x0 - 1, 0), min(x0 + 2, nx)):
            for iy in range(max(y0 - 1, 0), min(y0 + 2, ny)):
                for iz in range(max(z0 - 1, 0), min(z0 + 2, nz)):
                    k = (ix * ny + iy) * nz + iz
                    for p in range(start[k], start[k + 1]):
                        i = order[p]
                        dx = pos[i, 0] - query[q, 0]
                        dy = pos[i, 1] - query[q, 1]
                        dz = pos[i, 2] - query[q, 2]
                        if dx * dx + dy * dy + dz * dz <= r2:
                            buf[cnt] = i
                            cnt += 1
        if cnt < min_neighbors:
            continue
        for d in range(3):
            for p in range(cnt):
                tmp[p] = vel[buf[p], d]
            out_v[q, d] = _median_inplace(tmp, cnt)
        for p in range(cnt):
            dx = vel[buf[p], 0] - out_v[q, 0]
            dy = vel[buf[p], 1] - out_v[q, 1]
            dz = vel[buf[p], 2] - out_v[q, 2]
            s = dx * dx + dy * dy + dz * dz
            tmp[p] = c_sqrt(s)
        out_disp[q] = _median_inplace(tmp, cnt)
        out_valid[q] = 1
