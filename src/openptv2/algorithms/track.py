# ruff: noqa: E402,F401
"""Tracking algorithms — Python translation of lib/src/track.c."""

import cython
import numpy as np

if cython.compiled:
    from cython.cimports.libc.math import (
        acos as c_acos,
    )
    from cython.cimports.libc.math import (
        cos as c_cos,
    )
    from cython.cimports.libc.math import (
        sin as c_sin,
    )
    from cython.cimports.libc.math import (
        sqrt as c_sqrt,
    )
else:
    from math import acos as c_acos
    from math import cos as c_cos
    from math import sin as c_sin
    from math import sqrt as c_sqrt

_M_PI: cython.double = 3.141592653589793

from .constants import (
    ADD_PART,
    COORD_UNUSED,
    CORRES_NONE,
    MAX_CANDS,
    PT_UNUSED,
    TR_BUFSPACE,
    TR_MAX_CAMS,
    TR_UNUSED,
)
from .multimed import (
    multimed_r_nlay_iterative as _multimed_r_nlay_iterative,
)

if cython.compiled:
    from cython.cimports.openptv2.algorithms.multimed import (
        _mmlut_lookup_core,
    )
else:
    from .multimed import (
        _mmlut_lookup_core,
    )
from .track_kernels import (
    candsearch_in_pix_fast as _candsearch_in_pix_fast,
)
from .track_kernels import (
    candsearch_in_pix_rest_fast as _candsearch_in_pix_rest_fast,
)
from .track_kernels import (
    pack_cal_array as _pack_cal_array,
)
from .track_kernels import (
    pack_mmlut as _pack_mmlut,
)
from .track_kernels import (
    point_to_pixel_fast as _point_to_pixel_fast_kernel,
)
from .track_kernels import (
    searchquader_fast as _searchquader_fast,
)
from .track_kernels import (
    sorted_candidates_fast as _sorted_candidates_fast,
)
from .track_kernels import (
    trackback_loop_fast as _trackback_loop_fast,
)
from .track_kernels import (
    trackcorr_loop_fast as _trackcorr_loop_fast,
)
from .tracking_frame_buf import reset_links

Foundpix_dtype = np.dtype(
    [
        ("ftnr", np.int32),
        ("freq", np.int32),
        ("whichcam", np.int32, (4,)),
    ]
)


@cython.ccall
def _vec3_dist(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return c_sqrt(dx * dx + dy * dy + dz * dz)


@cython.ccall
def _pack_cams_fast(cals, mm):
    """Pack all cameras for compiled: returns (cal_arrays, mmlut_tuples)."""
    cal_arrays = [_pack_cal_array(c, mm) for c in cals]
    mmlut_tuples = [_pack_mmlut(c) for c in cals]
    return cal_arrays, mmlut_tuples


@cython.ccall
def _pack_cams_fast_tuples(fast_cals, fast_mmluts):
    """Convert lists to tuples for kernel functions."""
    # Manual list building — generator expressions not supported in ccall
    t0 = []
    t1 = []
    t2 = []
    t3 = []
    t4 = []
    for m in fast_mmluts:
        t0.append(m[0])
        t1.append(m[1])
        t2.append(m[2])
        t3.append(m[3])
        t4.append(m[4])
    return (
        tuple(fast_cals),
        tuple(t0),
        tuple(t1),
        tuple(t2),
        tuple(t3),
        tuple(t4),
    )


@cython.ccall
def _ptp_fast(
    pos, cal_arr, mmlut_tup, imx_half, imy_half, inv_pix_x, inv_pix_y, chfield
):
    """Call the compiled kernel with pre-packed arrays."""
    has_mmlut = 1 if len(mmlut_tup[0]) > 0 else 0
    return _point_to_pixel_fast_kernel(
        pos,
        cal_arr,
        mmlut_tup[0],
        mmlut_tup[1],
        mmlut_tup[2],
        mmlut_tup[3],
        mmlut_tup[4],
        has_mmlut,
        imx_half,
        imy_half,
        inv_pix_x,
        inv_pix_y,
        chfield,
    )


@cython.ccall
def _pack_cal(cal, mm):
    """Pre-extract calibration fields into a tuple for fast access."""
    ext = cal.ext_par
    ip = cal.int_par
    gp = cal.glass_par
    ap = cal.added_par
    gx = gp.vec_x
    gy = gp.vec_y
    gz = gp.vec_z
    dist_o_glas = c_sqrt(gx * gx + gy * gy + gz * gz)
    inv_dog = 1.0 / dist_o_glas
    mmlut = cal.mmlut
    mmlut_data = mmlut.data
    return (
        ext.x0,
        ext.y0,
        ext.z0,
        ext.dm[0, 0],
        ext.dm[1, 0],
        ext.dm[2, 0],
        ext.dm[0, 1],
        ext.dm[1, 1],
        ext.dm[2, 1],
        ext.dm[0, 2],
        ext.dm[1, 2],
        ext.dm[2, 2],
        ip.cc,
        ip.xh,
        ip.yh,
        gx,
        gy,
        gz,
        dist_o_glas,
        inv_dog,
        mm.n1,
        mm.n2[0],
        mm.n3,
        mm.d[0],
        ap.k1,
        ap.k2,
        ap.k3,
        ap.p1,
        ap.p2,
        ap.scx,
        ap.she,
        mmlut_data,
        mmlut.origin if mmlut_data is not None else None,
        mmlut.nr if mmlut_data is not None else 0,
        mmlut.nz if mmlut_data is not None else 0,
        mmlut.rw if mmlut_data is not None else 0,
    )


@cython.ccall
def _point_to_pixel_packed(pos, pc, imx_half, imy_half, inv_pix_x, inv_pix_y, chfield):
    """Project 3D position to pixel coordinates using pre-packed calibration."""
    pos0: cython.double = pos[0]
    pos1: cython.double = pos[1]
    pos2: cython.double = pos[2]

    (
        ext_x0,
        ext_y0,
        ext_z0,
        dm00,
        dm10,
        dm20,
        dm01,
        dm11,
        dm21,
        dm02,
        dm12,
        dm22,
        int_cc,
        xh,
        yh,
        gx,
        gy,
        gz,
        dist_o_glas,
        inv_dog,
        mm_n1,
        mm_n2_0,
        mm_n3,
        mm_d0,
        k1,
        k2,
        k3,
        p1,
        p2,
        scx,
        she,
        mmlut_data,
        mmlut_origin,
        mmlut_nr,
        mmlut_nz,
        mmlut_rw,
    ) = pc

    dot_cam = ext_x0 * gx + ext_y0 * gy + ext_z0 * gz
    dist_cam_glas = dot_cam * inv_dog - dist_o_glas - mm_d0

    dot_pos = pos0 * gx + pos1 * gy + pos2 * gz
    dist_point_glas = dot_pos * inv_dog - dist_o_glas

    s_cam = dist_cam_glas * inv_dog
    cc_x = ext_x0 - gx * s_cam
    cc_y = ext_y0 - gy * s_cam
    cc_z = ext_z0 - gz * s_cam

    s_pt = dist_point_glas * inv_dog
    cp_x = pos0 - gx * s_pt
    cp_y = pos1 - gy * s_pt
    cp_z = pos2 - gz * s_pt

    ext_t_z0 = dist_cam_glas + mm_d0

    s_d = mm_d0 * inv_dog
    ag_x = cc_x - gx * s_d
    ag_y = cc_y - gy * s_d
    ag_z = cc_z - gz * s_d
    tmp_x = cp_x - ag_x
    tmp_y = cp_y - ag_y
    tmp_z = cp_z - ag_z

    pos_t_0 = c_sqrt(tmp_x * tmp_x + tmp_y * tmp_y + tmp_z * tmp_z)
    pos_t_2 = dist_point_glas

    # === mmlut lookup + multimed_nlay (inlined) ===
    # radial_shift < 0 = no valid LUT entry (miss / invalid cell); a LUT
    # value of exactly 1.0 is a hit. Fallback below is single-layer: for
    # multi-layer rigs the LUT (built over the whole volume + margin) is
    # the accurate path, this only covers out-of-volume search points.
    radial_shift = -1.0
    if mmlut_data is not None:
        tx = pos_t_0 - mmlut_origin[0]
        ty = -mmlut_origin[1]
        tz = pos_t_2 - mmlut_origin[2]
        mmf = _mmlut_lookup_core(tx, ty, tz, mmlut_nr, mmlut_nz, mmlut_rw, mmlut_data)
        if mmf > 0:
            radial_shift = mmf
    if radial_shift < 0.0:
        radial_shift = _multimed_r_nlay_iterative(
            pos_t_0,
            0.0,
            pos_t_2,
            0.0,
            0.0,
            ext_t_z0,
            mm_n1,
            mm_n2_0,
            mm_n3,
            mm_d0,
        )
    X_t = pos_t_0 * radial_shift

    # === back_trans_point (inlined) ===
    s_z = -pos_t_2 * inv_dog
    bx = ag_x - gx * s_z
    by = ag_y - gy * s_z
    bz = ag_z - gz * s_z

    if pos_t_0 > 0:
        s_x = -X_t / pos_t_0
        bx -= tmp_x * s_x
        by -= tmp_y * s_x
        bz -= tmp_z * s_x

    # === perspective projection ===
    dx = bx - ext_x0
    dy = by - ext_y0
    dz = bz - ext_z0

    deno = dm02 * dx + dm12 * dy + dm22 * dz
    x = -int_cc * (dm00 * dx + dm10 * dy + dm20 * dz) / deno
    y = -int_cc * (dm01 * dx + dm11 * dy + dm21 * dz) / deno

    # === flat_to_dist + distort_brown_affin (inlined) ===
    x += xh
    y += yh
    r = c_sqrt(x * x + y * y)
    if r < 1e-10:
        x_dist = 0.0
        y_dist = 0.0
    else:
        r2 = r * r
        r4 = r2 * r2
        radial_factor = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2
        xd = x * radial_factor + p1 * (r2 + 2 * x * x) + 2 * p2 * x * y
        yd = y * radial_factor + p2 * (r2 + 2 * y * y) + 2 * p1 * x * y
        sin_she = c_sin(she)
        cos_she = c_cos(she)
        x_dist = scx * xd - sin_she * yd
        y_dist = cos_she * yd

    # === metric_to_pixel (inlined) ===
    x_pixel = x_dist * inv_pix_x + imx_half
    y_pixel = imy_half - y_dist * inv_pix_y

    if chfield == 1:
        y_pixel = (y_pixel - 1.0) * 0.5
    elif chfield == 2:
        y_pixel = y_pixel * 0.5

    return x_pixel, y_pixel


def _point_to_pixel_fast(pos, cal, imx, imy, pix_x, pix_y, chfield, mm):
    """Project 3D position to pixel coordinates — convenience wrapper."""
    pc = _pack_cal(cal, mm)
    return _point_to_pixel_packed(
        pos, pc, imx * 0.5, imy * 0.5, 1.0 / pix_x, 1.0 / pix_y, chfield
    )


@cython.ccall
def predict(prev_pos, curr_pos, c):
    prev_pos = np.asarray(prev_pos)
    curr_pos = np.asarray(curr_pos)
    c[:] = curr_pos + (curr_pos - prev_pos)


@cython.ccall
def search_volume_center_moving(prev_pos, curr_pos):
    prev_pos = np.asarray(prev_pos)
    curr_pos = np.asarray(curr_pos)
    return curr_pos + (curr_pos - prev_pos)


@cython.ccall
def pos3d_in_bounds(pos, bounds):
    x, y, z = pos
    return bool(
        bounds.dvxmin < x < bounds.dvxmax
        and bounds.dvymin < y < bounds.dvymax
        and bounds.dvzmin < z < bounds.dvzmax
    )


@cython.ccall
def angle_acc(start, pred, cand):
    v0x: cython.double = pred[0] - start[0]
    v0y: cython.double = pred[1] - start[1]
    v0z: cython.double = pred[2] - start[2]
    v1x: cython.double = cand[0] - start[0]
    v1y: cython.double = cand[1] - start[1]
    v1z: cython.double = cand[2] - start[2]
    angle: cython.double
    norm0: cython.double
    norm1: cython.double
    dot: cython.double
    dx: cython.double
    dy: cython.double
    dz: cython.double
    acc: cython.double

    if v0x == -v1x and v0y == -v1y and v0z == -v1z:
        angle = 200.0
    elif v0x == v1x and v0y == v1y and v0z == v1z:
        angle = 0.0
    else:
        norm0 = c_sqrt(v0x * v0x + v0y * v0y + v0z * v0z)
        norm1 = c_sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
        if norm0 == 0 or norm1 == 0:
            angle = 0.0
        else:
            dot = (v0x * v1x + v0y * v1y + v0z * v1z) / (norm0 * norm1)
            if dot > 1.0:
                dot = 1.0
            elif dot < -1.0:
                dot = -1.0
            angle = c_acos(dot) * 200.0 / _M_PI

    dx = v1x - v0x
    dy = v1y - v0y
    dz = v1z - v0z
    acc = c_sqrt(dx * dx + dy * dy + dz * dz)
    return angle, acc


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def candsearch_in_pix(next_targets, num_targets, cent_x, cent_y, dl, dr, du, dd, cpar):
    p = [PT_UNUSED] * 4
    xmin: cython.double = cent_x - dl
    xmax: cython.double = cent_x + dr
    ymin: cython.double = cent_y - du
    ymax: cython.double = cent_y + dd
    p1: cython.int
    p2: cython.int
    p3: cython.int
    p4: cython.int
    j: cython.Py_ssize_t
    j0: cython.int
    dj: cython.int
    dmin: cython.double
    d: cython.double
    d1: cython.double
    d2: cython.double
    d3: cython.double
    d4: cython.double

    if xmin < 0.0:
        xmin = 0.0
    if xmax > cpar.imx:
        xmax = cpar.imx
    if ymin < 0.0:
        ymin = 0.0
    if ymax > cpar.imy:
        ymax = cpar.imy

    p1 = p2 = p3 = p4 = PT_UNUSED
    dmin = 1e20
    d1 = d2 = d3 = d4 = dmin

    if not (0.0 <= cent_x <= cpar.imx and 0.0 <= cent_y <= cpar.imy):
        return p

    # first target that isn't before the window: an exact lower bound. The
    # halving jump that was here, with a step back of 12, could stop up to
    # log2(n) places past it and skip the window's first targets (liboptv 2115799).
    j0 = 0
    dj = num_targets
    while j0 < dj:
        j = j0 + (dj - j0) // 2
        if next_targets[j].y < ymin:
            j0 = j + 1
        else:
            dj = j

    for j in range(j0, num_targets):
        t = next_targets[j]
        if t.tnr != TR_UNUSED:
            if t.y > ymax:
                break
            if t.x > xmin and t.x < xmax and t.y > ymin and t.y < ymax:
                d = c_sqrt((cent_x - t.x) ** 2 + (cent_y - t.y) ** 2)

                if d < dmin:
                    dmin = d

                if d < d1:
                    p4, p3, p2, p1 = p3, p2, p1, j
                    d4, d3, d2, d1 = d3, d2, d1, d
                elif d1 < d < d2:
                    p4, p3, p2 = p3, p2, j
                    d4, d3, d2 = d3, d2, d
                elif d2 < d < d3:
                    p4, p3 = p3, j
                    d4, d3 = d3, d
                elif d3 < d < d4:
                    p4 = j
                    d4 = d

    p[0], p[1], p[2], p[3] = p1, p2, p3, p4
    return p


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def candsearch_in_pix_rest(
    next_targets, num_targets, cent_x, cent_y, dl, dr, du, dd, p, cpar
):
    xmin: cython.double = cent_x - dl
    xmax: cython.double = cent_x + dr
    ymin: cython.double = cent_y - du
    ymax: cython.double = cent_y + dd
    counter: cython.int
    j: cython.Py_ssize_t
    j0: cython.int
    dj: cython.int
    dmin: cython.double
    d: cython.double

    if xmin < 0.0:
        xmin = 0.0
    if xmax > cpar.imx:
        xmax = cpar.imx
    if ymin < 0.0:
        ymin = 0.0
    if ymax > cpar.imy:
        ymax = cpar.imy

    p[0] = PT_UNUSED
    counter = 0
    dmin = 1e20

    if not (0.0 <= cent_x <= cpar.imx and 0.0 <= cent_y <= cpar.imy):
        return 0

    # first target that isn't before the window: an exact lower bound. The
    # halving jump that was here, with a step back of 12, could stop up to
    # log2(n) places past it and skip the window's first targets (liboptv 2115799).
    j0 = 0
    dj = num_targets
    while j0 < dj:
        j = j0 + (dj - j0) // 2
        if next_targets[j].y < ymin:
            j0 = j + 1
        else:
            dj = j

    for j in range(j0, num_targets):
        t = next_targets[j]
        if t.tnr == TR_UNUSED:
            if t.y > ymax:
                break
            if t.x > xmin and t.x < xmax and t.y > ymin and t.y < ymax:
                d = c_sqrt((cent_x - t.x) ** 2 + (cent_y - t.y) ** 2)
                if d < dmin:
                    dmin = d
                    p[0] = j
                    counter = 1

    return counter


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def reset_foundpix_array(arr, n, num_cams):
    i: cython.Py_ssize_t
    j: cython.Py_ssize_t
    for i in range(n):
        arr[i][0] = TR_UNUSED  # ftnr
        arr[i][1] = 0  # freq
        for j in range(num_cams):
            arr[i][2][j] = 0  # whichcam


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def copy_foundpix_array(dest, src, n, num_cams):
    i: cython.Py_ssize_t
    j: cython.Py_ssize_t
    for i in range(n):
        dest[i][0] = src[i][0]
        dest[i][1] = src[i][1]
        for j in range(num_cams):
            dest[i][2][j] = src[i][2][j]


def _make_foundpix(num_cams):
    """Create a single foundpix entry as [ftnr, freq, whichcam_list]."""
    return [TR_UNUSED, 0, [0] * num_cams]


def _make_foundpix_array(n, num_cams):
    """Create array of n foundpix entries as plain Python lists."""
    return [_make_foundpix(num_cams) for _ in range(n)]


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def sort_candidates_by_freq(items, num_cams):
    n: cython.int = num_cams * MAX_CANDS
    i: cython.Py_ssize_t
    j: cython.Py_ssize_t
    m: cython.Py_ssize_t
    ftnr_i: cython.int
    different: cython.int

    for i in range(n):
        ftnr_i = items[i][0]
        for j in range(num_cams):
            for m in range(MAX_CANDS):
                if ftnr_i == items[MAX_CANDS * j + m][0]:
                    items[i][2][j] = 1

    for i in range(n):
        ftnr_i = items[i][0]
        if ftnr_i != TR_UNUSED:
            wc = items[i][2]
            for j in range(num_cams):
                if wc[j] == 1:
                    items[i][1] += 1

    for i in range(1, n):
        for j in range(n - 1, i - 1, -1):
            if items[j - 1][1] < items[j][1]:
                items[j - 1], items[j] = items[j], items[j - 1]

    for i in range(n):
        ftnr_i = items[i][0]
        for j in range(i + 1, n):
            if items[j][0] == ftnr_i or items[j][1] < 2:
                items[j][1] = 0
                items[j][0] = TR_UNUSED

    for i in range(1, n):
        for j in range(n - 1, i - 1, -1):
            if items[j - 1][1] < items[j][1]:
                items[j - 1], items[j] = items[j], items[j - 1]

    different = 0
    for i in range(n):
        if items[i][1] != 0:
            different += 1
    return different


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def sort(n, a, b):
    """Bubble sort arrays a and b by ascending a values, in-place (matches C)."""
    i: cython.Py_ssize_t
    flag = True
    while flag:
        flag = False
        for i in range(n - 1):
            if a[i] > a[i + 1]:
                a[i], a[i + 1] = a[i + 1], a[i]
                b[i], b[i + 1] = b[i + 1], b[i]
                flag = True


@cython.ccall
def point_to_pixel(point, cal, cpar):
    return _point_to_pixel_fast(
        point,
        cal,
        cpar.imx,
        cpar.imy,
        cpar.pix_x,
        cpar.pix_y,
        cpar.chfield,
        cpar.mm,
    )


@cython.ccall
def searchquader(
    point, tpar, cpar, calib, _packed_cals=None, _pix_info=None, _fast_tuples=None
):
    num_cams = cpar.num_cams

    px, py, pz = point[0], point[1], point[2]
    dxmin, dymin, dzmin = tpar.dvxmin, tpar.dvymin, tpar.dvzmin
    dxmax, dymax, dzmax = tpar.dvxmax, tpar.dvymax, tpar.dvzmax

    quader = np.empty((8, 3))
    for pt in range(8):
        quader[pt, 0] = px + (dxmax if pt & 1 else dxmin)
        quader[pt, 1] = py + (dymax if pt & 2 else dymin)
        quader[pt, 2] = pz + (dzmax if pt & 4 else dzmin)

    if _pix_info is not None:
        c_imx, c_imy, imx_half, imy_half, inv_pix_x, inv_pix_y, c_chfield = _pix_info
    else:
        c_imx = cpar.imx
        c_imy = cpar.imy
        imx_half = c_imx * 0.5
        imy_half = c_imy * 0.5
        inv_pix_x = 1.0 / cpar.pix_x
        inv_pix_y = 1.0 / cpar.pix_y
        c_chfield = cpar.chfield

    if _fast_tuples is not None:
        cal_t, md_t, mo_t, mnr_t, mnz_t, mrw_t = _fast_tuples
        pos_arr = np.asarray(point, dtype=np.float64)
        return _searchquader_fast(
            pos_arr,
            quader,
            num_cams,
            cal_t,
            md_t,
            mo_t,
            mnr_t,
            mnz_t,
            mrw_t,
            imx_half,
            imy_half,
            inv_pix_x,
            inv_pix_y,
            c_chfield,
            c_imx,
            c_imy,
        )

    if _packed_cals is None:
        c_mm = cpar.mm
        _packed_cals = [_pack_cal(calib[i], c_mm) for i in range(num_cams)]

    xr = np.zeros(num_cams)
    xl = np.zeros(num_cams)
    yd = np.zeros(num_cams)
    yu = np.zeros(num_cams)

    for i in range(num_cams):
        pc = _packed_cals[i]
        xr_i = 0.0
        xl_i = float(c_imx)
        yd_i = 0.0
        yu_i = float(c_imy)

        cx, cy = _point_to_pixel_packed(
            point, pc, imx_half, imy_half, inv_pix_x, inv_pix_y, c_chfield
        )
        for pt in range(8):
            corner_x, corner_y = _point_to_pixel_packed(
                quader[pt], pc, imx_half, imy_half, inv_pix_x, inv_pix_y, c_chfield
            )
            if corner_x < xl_i:
                xl_i = corner_x
            if corner_y < yu_i:
                yu_i = corner_y
            if corner_x > xr_i:
                xr_i = corner_x
            if corner_y > yd_i:
                yd_i = corner_y

        if xl_i < 0:
            xl_i = 0
        if yu_i < 0:
            yu_i = 0
        if xr_i > c_imx:
            xr_i = c_imx
        if yd_i > c_imy:
            yd_i = c_imy

        xr[i] = xr_i - cx
        xl[i] = cx - xl_i
        yd[i] = yd_i - cy
        yu[i] = cy - yu_i

    return xr, xl, yd, yu


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def register_closest_neighbs(
    targets,
    num_targets,
    cam,
    cent_x,
    cent_y,
    dl,
    dr,
    du,
    dd,
    reg,
    cpar,
    _targ_x=None,
    _targ_y=None,
    _targ_tnr=None,
):
    p0, p1, p2, p3 = _candsearch_in_pix_fast(
        _targ_x,
        _targ_y,
        _targ_tnr,
        num_targets,
        cent_x,
        cent_y,
        dl,
        dr,
        du,
        dd,
        cpar.imx,
        cpar.imy,
        TR_UNUSED,
    )
    all_cands = [p0, p1, p2, p3]
    cand: cython.Py_ssize_t
    for cand in range(MAX_CANDS):
        if cand >= len(all_cands) or all_cands[cand] == PT_UNUSED:
            reg[cand][0] = TR_UNUSED
        else:
            reg[cand][2][cam] = 1
            reg[cand][0] = int(_targ_tnr[all_cands[cand]])


@cython.ccall
def sorted_candidates_in_volume(
    center, center_proj, frm, run, _packed_cals=None, _pix_info=None, _fast_tuples=None
):
    num_cams = frm.num_cams

    cal_t, md_t, mo_t, mnr_t, mnz_t, mrw_t = _fast_tuples
    if _pix_info is not None:
        c_imx, c_imy, imx_half, imy_half, inv_pix_x, inv_pix_y, c_chfield = _pix_info
    else:
        c_imx = run.cpar.imx
        c_imy = run.cpar.imy
        imx_half = c_imx * 0.5
        imy_half = c_imy * 0.5
        inv_pix_x = 1.0 / run.cpar.pix_x
        inv_pix_y = 1.0 / run.cpar.pix_y
        c_chfield = run.cpar.chfield

    center_arr = np.asarray(center, dtype=np.float64)
    cpx = np.array([center_proj[j][0] for j in range(num_cams)], dtype=np.float64)
    cpy = np.array([center_proj[j][1] for j in range(num_cams)], dtype=np.float64)
    nt = np.array(frm.num_targets[:num_cams], dtype=np.int32)

    ftnr, freq, whichcam, num_cands = _sorted_candidates_fast(
        center_arr,
        cpx,
        cpy,
        num_cams,
        MAX_CANDS,
        cal_t,
        md_t,
        mo_t,
        mnr_t,
        mnz_t,
        mrw_t,
        frm.targ_x[:num_cams],
        frm.targ_y[:num_cams],
        frm.targ_tnr[:num_cams],
        nt,
        run.tpar.dvxmin,
        run.tpar.dvxmax,
        run.tpar.dvymin,
        run.tpar.dvymax,
        run.tpar.dvzmin,
        run.tpar.dvzmax,
        imx_half,
        imy_half,
        inv_pix_x,
        inv_pix_y,
        c_chfield,
        c_imx,
        c_imy,
        TR_UNUSED,
    )
    if num_cands > 0:
        result = []
        for i in range(num_cands):
            result.append(
                {
                    "ftnr": int(ftnr[i]),
                    "freq": int(freq[i]),
                    "whichcam": list(whichcam[i]),
                }
            )
        result.append({"ftnr": TR_UNUSED, "freq": 0, "whichcam": [0] * num_cams})
        return result
    return None


@cython.ccall
def assess_new_position(
    pos,
    targ_pos,
    cand_inds,
    frm,
    run,
    _fast_cals=None,
    _fast_mmluts=None,
    _pix_info=None,
):
    from .trafo import dist_to_flat, pixel_to_metric

    left: cython.double = ADD_PART
    right: cython.double = ADD_PART
    up: cython.double = ADD_PART
    down: cython.double = ADD_PART
    cam: cython.Py_ssize_t
    valid_cams: cython.int
    best: cython.int
    num_cands: cython.int

    for cam in range(TR_MAX_CAMS):
        targ_pos[cam][0] = targ_pos[cam][1] = COORD_UNUSED

    c_imx = run.cpar.imx
    c_imy = run.cpar.imy

    if _pix_info is not None:
        _, _, imx_half, imy_half, inv_pix_x, inv_pix_y, c_chfield = _pix_info
    else:
        imx_half = c_imx * 0.5
        imy_half = c_imy * 0.5
        inv_pix_x = 1.0 / run.cpar.pix_x
        inv_pix_y = 1.0 / run.cpar.pix_y
        c_chfield = run.cpar.chfield

    for cam in range(run.cpar.num_cams):
        px, py = _ptp_fast(
            pos,
            _fast_cals[cam],
            _fast_mmluts[cam],
            imx_half,
            imy_half,
            inv_pix_x,
            inv_pix_y,
            c_chfield,
        )

        best, num_cands = _candsearch_in_pix_rest_fast(
            frm.targ_x[cam],
            frm.targ_y[cam],
            frm.targ_tnr[cam],
            frm.num_targets[cam],
            px,
            py,
            left,
            right,
            up,
            down,
            c_imx,
            c_imy,
            TR_UNUSED,
        )
        if num_cands > 0:
            cand_inds[cam][0] = best

        if num_cands > 0:
            _ix = cand_inds[cam][0]
            targ_pos[cam][0] = frm.targ_x[cam][_ix]
            targ_pos[cam][1] = frm.targ_y[cam][_ix]

    valid_cams = 0
    for cam in range(run.cpar.num_cams):
        if targ_pos[cam][0] != COORD_UNUSED and targ_pos[cam][1] != COORD_UNUSED:
            mx, my = pixel_to_metric(targ_pos[cam][0], targ_pos[cam][1], run.cpar)
            cal = run.cal[cam]
            fx, fy = dist_to_flat(
                mx,
                my,
                cal.int_par.xh,
                cal.int_par.yh,
                cal.added_par.k1,
                cal.added_par.k2,
                cal.added_par.k3,
                cal.added_par.p1,
                cal.added_par.p2,
                cal.added_par.scx,
                cal.added_par.she,
                run.flatten_tol,
            )
            targ_pos[cam][0] = fx
            targ_pos[cam][1] = fy
            valid_cams += 1
    return valid_cams


@cython.ccall
def add_particle(frm, pos, cand_inds):
    num_parts = frm.num_parts
    ref_path_inf = frm.path_info[num_parts]
    ref_path_inf.x[:] = pos
    reset_links(ref_path_inf)

    ref_corres = frm.correspond[num_parts]
    for cam in range(frm.num_cams):
        ref_corres.p[cam] = CORRES_NONE
        if cand_inds[cam][0] != PT_UNUSED:
            _ix = cand_inds[cam][0]
            frm.targets[cam][_ix].tnr = num_parts
            frm.targ_tnr[cam][_ix] = num_parts
            ref_corres.p[cam] = _ix
            ref_corres.nr = num_parts
    frm.num_parts += 1


@cython.ccall
def track_forward_start(run):
    for step in range(run.seq_par.first, run.seq_par.first + TR_BUFSPACE - 1):
        run.fb.read_frame_at_end(step, read_links=False)
        run.fb.fb_next()
    run.fb.fb_prev()


@cython.ccall
def _sync_soa_to_aos(frm):
    """Fast SoA->AoS sync — only copies fields needed for file I/O."""
    for i in range(frm.num_parts):
        p = frm.path_info[i]
        p.x[:] = frm.path_x[i]
        p.prev = int(frm.path_prev[i])
        p.next_idx = int(frm.path_next[i])
        p.prio = int(frm.path_prio[i])

        c = frm.correspond[i]
        c.nr = int(frm.corres_nr[i])
        c.p[:] = frm.corres_p[i]

    for cam in range(frm.num_cams):
        tnr_arr = frm.targ_tnr[cam]
        for j in range(frm.num_targets[cam]):
            frm.targets[cam][j].tnr = int(tnr_arr[j])


@cython.ccall
def trackcorr_c_loop(run_info, step, num_threads=None):
    fb = run_info.fb
    cal = run_info.cal
    tpar = run_info.tpar
    vpar = run_info.vpar
    cpar = run_info.cpar

    c_imx = cpar.imx
    c_imy = cpar.imy
    imx_half = c_imx * 0.5
    imy_half = c_imy * 0.5
    inv_pix_x = 1.0 / cpar.pix_x
    inv_pix_y = 1.0 / cpar.pix_y
    c_chfield = cpar.chfield
    c_mm = cpar.mm

    fast_cals, fast_mmluts = _pack_cams_fast(cal, c_mm)
    cal_t, md_t, mo_t, mnr_t, mnz_t, mrw_t = _pack_cams_fast_tuples(
        fast_cals, fast_mmluts
    )
    cal_arr = np.asarray(list(cal_t), dtype=np.float64)
    md_arr = list(md_t)
    mo_arr = np.asarray(list(mo_t), dtype=np.float64)
    mnr_arr = np.array(list(mnr_t), dtype=np.int32)
    mnz_arr = np.array(list(mnz_t), dtype=np.int32)
    mrw_arr = np.array(list(mrw_t), dtype=np.float64)

    nc = fb.num_cams
    orig_parts = fb.buf[1].num_parts

    # Per-step candidate appearance: mean grey sum over each frame-2
    # particle's claimed targets (target->particle inversion). -1 where
    # a particle claims no targets. Feeds the app_weight cost term.
    maxparts2 = fb.buf[2].path_x.shape[0]
    cand_app_2 = np.full(maxparts2, -1.0, dtype=np.float64)
    _sums = np.zeros(maxparts2, dtype=np.float64)
    _cnts = np.zeros(maxparts2, dtype=np.int32)
    for _cam in range(nc):
        _nt = int(fb.buf[2].num_targets[_cam])
        _tnr = np.asarray(fb.buf[2].targ_tnr[_cam, :_nt])
        _sg = np.asarray(fb.buf[2].targ_sumg[_cam, :_nt])
        _ok = (_tnr >= 0) & (_tnr < maxparts2)
        np.add.at(_sums, _tnr[_ok], _sg[_ok])
        np.add.at(_cnts, _tnr[_ok], 1)
    _has = _cnts > 0
    cand_app_2[_has] = _sums[_has] / _cnts[_has]

    # Per-particle gate freedom set by an external scheduler (phase-aware
    # tracking); None/absent -> all ones = configured behaviour exactly.
    _gs = getattr(run_info, "gate_scale", None)
    _maxp1 = fb.buf[1].path_x.shape[0]
    if _gs is None:
        gate_scale = np.ones(_maxp1, dtype=np.float64)
    else:
        gate_scale = np.asarray(_gs, dtype=np.float64)
        if gate_scale.shape[0] < _maxp1:
            gate_scale = np.ones(_maxp1, dtype=np.float64)

    # Synchronize path data from AoS to SoA
    fb.buf[0]._sync_path_to_soa()
    fb.buf[1]._sync_path_to_soa()
    fb.buf[2]._sync_path_to_soa()
    fb.buf[3]._sync_path_to_soa()

    # Target arrays are native 2D on Frame — pass directly
    np.array(fb.buf[1].num_targets[:nc], dtype=np.int32)
    np2 = np.array([fb.buf[2].num_parts], dtype=np.int32)
    np3 = np.array([fb.buf[3].num_parts], dtype=np.int32)
    nt2 = np.array(fb.buf[2].num_targets[:nc], dtype=np.int32)
    nt3 = np.array(fb.buf[3].num_targets[:nc], dtype=np.int32)

    # Check if candidate search grid is requested or required. If targets in
    # frame 2 or 3 are not monotonically non-decreasing in y, auto-promote
    # to grid search to prevent the legacy binary-search from skipping targets.
    use_grid = int(getattr(run_info, "use_grid", 0))
    if not use_grid:
        for buf_idx in (2, 3):
            for c in range(nc):
                _nt = int(fb.buf[buf_idx].num_targets[c])
                if _nt > 1:
                    _ty = np.asarray(fb.buf[buf_idx].targ_y[c, :_nt])
                    if not (np.diff(_ty) >= -1e-7).all():
                        use_grid = 1
                        break
            if use_grid:
                break

    count1, num_added = _trackcorr_loop_fast(
        orig_parts,
        fb.buf[0].path_x,
        fb.buf[1].path_x,
        fb.buf[1].path_prev,
        fb.buf[1].path_next,
        fb.buf[1].path_inlist,
        fb.buf[1].path_finaldecis,
        fb.buf[1].path_decis,
        fb.buf[1].path_linkdecis,
        fb.buf[1].corres_p,
        fb.buf[1].targ_x,
        fb.buf[1].targ_y,
        fb.buf[1].targ_tnr,
        fb.buf[1].targ_sumg,
        fb.buf[2].path_x,
        fb.buf[2].path_prev,
        fb.buf[2].path_next,
        fb.buf[2].path_inlist,
        fb.buf[2].path_prio,
        fb.buf[2].path_finaldecis,
        fb.buf[2].path_decis,
        fb.buf[2].path_linkdecis,
        fb.buf[2].corres_p,
        fb.buf[2].corres_nr,
        fb.buf[2].targ_x,
        fb.buf[2].targ_y,
        fb.buf[2].targ_tnr,
        fb.buf[2].targ_sumg,
        cand_app_2,
        nt2,
        np2,
        fb.buf[3].path_x,
        fb.buf[3].path_prev,
        fb.buf[3].path_next,
        fb.buf[3].path_inlist,
        fb.buf[3].path_prio,
        fb.buf[3].path_finaldecis,
        fb.buf[3].path_decis,
        fb.buf[3].path_linkdecis,
        fb.buf[3].corres_p,
        fb.buf[3].corres_nr,
        fb.buf[3].targ_x,
        fb.buf[3].targ_y,
        fb.buf[3].targ_tnr,
        nt3,
        np3,
        cal_arr,
        md_arr,
        mo_arr,
        mnr_arr,
        mnz_arr,
        mrw_arr,
        tpar.dvxmin,
        tpar.dvxmax,
        tpar.dvymin,
        tpar.dvymax,
        tpar.dvzmin,
        tpar.dvzmax,
        tpar.dacc,
        tpar.dangle,
        int(tpar.add),
        run_info.lmax,
        vpar.X_lay[0],
        vpar.X_lay[1],
        run_info.ymin,
        run_info.ymax,
        vpar.Zmin_lay[0],
        vpar.Zmax_lay[1],
        nc,
        imx_half,
        imy_half,
        inv_pix_x,
        inv_pix_y,
        c_chfield,
        float(c_imx),
        float(c_imy),
        cpar.pix_x,
        cpar.pix_y,
        run_info.flatten_tol,
        1,  # num_threads
        int(getattr(run_info, "loser_retry", 1)),
        int(getattr(run_info, "cold_start_neighbour", 1)),
        float(getattr(run_info, "app_weight", 0.0)),
        gate_scale,
        use_grid,
    )

    fb.buf[2].num_parts = int(np2[0])
    fb.buf[3].num_parts = int(np3[0])

    _sync_soa_to_aos(fb.buf[1])
    _sync_soa_to_aos(fb.buf[2])
    _sync_soa_to_aos(fb.buf[3])

    print(
        f"step: {step}, curr: {fb.buf[1].num_parts}, "
        f"next: {fb.buf[2].num_parts}, links: {count1}, "
        f"lost: {fb.buf[1].num_parts - count1}, add: {num_added}"
    )

    run_info.npart = run_info.npart + fb.buf[1].num_parts
    run_info.nlinks = run_info.nlinks + count1

    fb.fb_next()
    fb.write_frame_from_start(step)
    if step < run_info.seq_par.last - 2:
        fb.read_frame_at_end(step + 3, read_links=False)
    else:
        fb.buf[fb.buf_len - 1].num_parts = 0


@cython.ccall
def trackcorr_c_finish(run_info, step):
    range_val = run_info.seq_par.last - run_info.seq_par.first
    if range_val > 0:
        npart = run_info.npart / range_val
        nlinks = run_info.nlinks / range_val
    else:
        npart = run_info.npart
        nlinks = run_info.nlinks
    print(
        f"Average over sequence, particles: {npart:5.1f}, "
        f"links: {nlinks:5.1f}, lost: {npart - nlinks:5.1f}"
    )

    run_info.fb.fb_next()
    run_info.fb.write_frame_from_start(step)


@cython.ccall
def trackback_c(run_info):

    cal = run_info.cal
    seq_par = run_info.seq_par
    tpar = run_info.tpar
    vpar = run_info.vpar
    cpar = run_info.cpar
    fb = run_info.fb

    c_imx = cpar.imx
    c_imy = cpar.imy
    imx_half = c_imx * 0.5
    imy_half = c_imy * 0.5
    inv_pix_x = 1.0 / cpar.pix_x
    inv_pix_y = 1.0 / cpar.pix_y
    c_chfield = cpar.chfield
    c_mm = cpar.mm
    fast_cals, fast_mmluts = _pack_cams_fast(cal, c_mm)
    cal_t, md_t, mo_t, mnr_t, mnz_t, mrw_t = _pack_cams_fast_tuples(
        fast_cals, fast_mmluts
    )
    cal_arr = np.asarray(list(cal_t), dtype=np.float64)
    md_arr = list(md_t)
    mo_arr = np.asarray(list(mo_t), dtype=np.float64)
    mnr_arr = np.array(list(mnr_t), dtype=np.int32)
    mnz_arr = np.array(list(mnz_t), dtype=np.int32)
    mrw_arr = np.array(list(mrw_t), dtype=np.float64)

    # Y limits of the observed volume, as in the forward loop. liboptv's
    # trackback_c left them at 0 (3DPTV filled them with volumedimension()),
    # so its volume check 0 < y < 0 never passed and trackback never added.
    Ymin = run_info.ymin
    Ymax = run_info.ymax
    npart = 0.0
    nlinks = 0.0

    for step in range(seq_par.last, seq_par.last - 4, -1):
        fb.read_frame_at_end(step, read_links=True)
        fb.fb_next()
    fb.fb_prev()

    nc = fb.num_cams

    for _bk_step in range(seq_par.last - 1, seq_par.first, -1):
        fb.buf[0]._sync_path_to_soa()
        fb.buf[1]._sync_path_to_soa()
        fb.buf[2]._sync_path_to_soa()
        fb.buf[3]._sync_path_to_soa()

        # cal_arr, md_arr, mo_arr, mnr_arr, mnz_arr, mrw_arr pre-flattened above
        num_parts_2 = np.array([fb.buf[2].num_parts], dtype=np.int32)
        nt2 = np.array(fb.buf[2].num_targets[:nc], dtype=np.int32)

        count1, num_added = _trackback_loop_fast(
            fb.buf[1].num_parts,
            fb.buf[0].path_x,
            fb.buf[1].path_x,
            fb.buf[1].path_prev,
            fb.buf[1].path_next,
            fb.buf[1].path_inlist,
            fb.buf[1].path_finaldecis,
            fb.buf[1].path_decis,
            fb.buf[1].path_linkdecis,
            fb.buf[2].path_x,
            fb.buf[2].path_prev,
            fb.buf[2].path_next,
            num_parts_2,
            fb.buf[2].targ_x,
            fb.buf[2].targ_y,
            fb.buf[2].targ_tnr,
            nt2,
            fb.buf[2].corres_p,
            fb.buf[2].corres_nr,
            fb.buf[2].path_inlist,
            fb.buf[2].path_prio,
            fb.buf[2].path_finaldecis,
            fb.buf[2].path_decis,
            fb.buf[2].path_linkdecis,
            fb.buf[3].path_x,
            fb.buf[3].path_prev,
            cal_arr,
            md_arr,
            mo_arr,
            mnr_arr,
            mnz_arr,
            mrw_arr,
            tpar.dvxmin,
            tpar.dvxmax,
            tpar.dvymin,
            tpar.dvymax,
            tpar.dvzmin,
            tpar.dvzmax,
            tpar.dacc,
            tpar.dangle,
            tpar.add,
            run_info.lmax,
            vpar.X_lay[0],
            vpar.X_lay[1],
            Ymin,
            Ymax,
            vpar.Zmin_lay[0],
            vpar.Zmax_lay[1],
            nc,
            imx_half,
            imy_half,
            inv_pix_x,
            inv_pix_y,
            c_chfield,
            c_imx,
            c_imy,
            cpar.pix_x,
            cpar.pix_y,
            run_info.flatten_tol,
        )

        fb.buf[2].num_parts = int(num_parts_2[0])

        _sync_soa_to_aos(fb.buf[1])
        _sync_soa_to_aos(fb.buf[2])

        print(
            f"step: {_bk_step}, curr: {fb.buf[1].num_parts}, "
            f"next: {fb.buf[2].num_parts}, links: {count1}, "
            f"lost: {fb.buf[1].num_parts - count1}, add: {num_added}"
        )

        npart = npart + fb.buf[1].num_parts
        nlinks = nlinks + count1

        fb.fb_next()
        fb.write_frame_from_start(_bk_step)
        if _bk_step > seq_par.first + 2:
            fb.read_frame_at_end(_bk_step - 3, read_links=True)

    denom = seq_par.last - seq_par.first - 1
    if denom > 0:
        npart /= denom
        nlinks /= denom

    print(
        f"Average over sequence, particles: {npart:5.1f}, "
        f"links: {nlinks:5.1f}, lost: {npart - nlinks:5.1f}"
    )

    fb.fb_next()
    fb.write_frame_from_start(seq_par.first)

    return nlinks


def is_compiled() -> bool:
    """Return whether this module is compiled to C."""
    return cython.compiled
