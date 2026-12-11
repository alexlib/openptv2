"""Multimedia model operations for refractive layer calculations.

Translation of lib/src/multimed.c and lib/include/multimed.h.

Handles:
- Radial shift calculations through multi-media interfaces
- Camera-point projections through glass
- Multimedia Look-Up Table (MmLut) operations
- Volume dimension calculations
"""

import os
from itertools import product
from typing import Any

import cython
import numpy as np
from cython.parallel import prange

if cython.compiled:
    from cython.cimports.libc.math import (
        asin as c_asin,
    )
    from cython.cimports.libc.math import (
        atan as c_atan,
    )
    from cython.cimports.libc.math import (
        sin as c_sin,
    )
    from cython.cimports.libc.math import (
        sqrt as c_sqrt,
    )
    from cython.cimports.libc.math import (
        tan as c_tan,
    )
else:
    from math import (
        asin as c_asin,
    )
    from math import (
        atan as c_atan,
    )
    from math import (
        sin as c_sin,
    )
    from math import (
        sqrt as c_sqrt,
    )
    from math import (
        tan as c_tan,
    )
if cython.compiled:
    from cython.cimports.libc.math import NAN as C_NAN
else:
    C_NAN = float("nan")

# NOTE: track_kernels imports are deferred to init_mmlut() to avoid a circular
# import when track_kernels_pixel imports _mmlut_lookup_core from this module.

# Y-remap mode constants (for interlaced cameras)
NO_REMAP: cython.int = 0
DOUBLED_PLUS_ONE: cython.int = 1
DOUBLED: cython.int = 2


@cython.ccall

# ── Internal multimedia kernels (moved from imgcoord.py) ────

def _multimed_r_1lay_iterative(
    pos_x: cython.double,
    pos_z: cython.double,
    ext_z0: cython.double,
    mm_n1: cython.double,
    mm_n2_0: cython.double,
    mm_n3: cython.double,
    mm_d0: cython.double,
) -> cython.double:
    if mm_n1 == 1.0 and mm_n2_0 == 1.0 and mm_n3 == 1.0:
        return 1.0

    r: cython.double = pos_x
    rq: cython.double = r

    it: cython.int
    beta1: cython.double
    sin_beta1: cython.double
    beta2: cython.double
    beta3: cython.double
    rbeta: cython.double
    rdiff: cython.double
    arg: cython.double

    # Constants for iteration
    n_iter: cython.int = 40
    tol: cython.double = 0.001

    for it in range(n_iter):
        beta1 = c_atan(rq / (ext_z0 - pos_z))
        sin_beta1 = c_sin(beta1)

        arg = sin_beta1 * mm_n1 / mm_n2_0
        if arg > 1.0:
            arg = 1.0
        elif arg < -1.0:
            arg = -1.0
        beta2 = c_asin(arg)

        arg = sin_beta1 * mm_n1 / mm_n3
        if arg > 1.0:
            arg = 1.0
        elif arg < -1.0:
            arg = -1.0
        beta3 = c_asin(arg)

        rbeta = (
            (ext_z0 - mm_d0) * c_tan(beta1)
            - pos_z * c_tan(beta3)
            + mm_d0 * c_tan(beta2)
        )
        rdiff = r - rbeta
        rq += rdiff

        if abs(rdiff) < tol:
            break
    else:
        return 1.0

    if r != 0.0:
        return rq / r
    else:
        return 1.0


@cython.ccall
@cython.inline
@cython.boundscheck(False)
@cython.wraparound(False)
def _multimed_nlay_core(
    pos_x: cython.double,
    pos_z: cython.double,
    ext_z0: cython.double,
    mm_n1: cython.double,
    mm_n2_0: cython.double,
    mm_n3: cython.double,
    mm_d0: cython.double,
    mmf: cython.double,
) -> tuple:
    radial_shift: cython.double = 1.0
    if mmf > 0.0:
        radial_shift = mmf
    else:
        radial_shift = _multimed_r_1lay_iterative(
            pos_x,
            pos_z,
            ext_z0,
            mm_n1,
            mm_n2_0,
            mm_n3,
            mm_d0,
        )

    Xq: cython.double = pos_x * radial_shift
    Yq: cython.double = 0.0

    return Xq, Yq


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def _multimed_r_nlay_glassframe(
    r: cython.double,
    z: cython.double,
    ext_t_z0: cython.double,
    mm_n1: cython.double,
    mm_n3: cython.double,
    mm_n2: cython.double[:],
    mm_d: cython.double[:],
    mm_nlay: cython.int,
) -> cython.double:
    """Radial shift factor in glass-transformed (meridional) coordinates.

    ``r`` is the radial coordinate (pos_t_0), ``z`` the axial coordinate
    (pos_t_2), ``ext_t_z0`` the transformed camera centre — the frame the
    MmLut grid is built in (see _init_mmlut_slice_nlay, whose iteration this
    extracts so LUT fills and runtime fallbacks share one implementation).

    Returns NaN when the iteration does not converge, so build-time cells
    can be marked invalid instead of silently storing 1.0 (no refraction).
    Callers that need a usable factor must replace NaN themselves.
    """
    if r == 0.0:
        return 1.0
    all_one: cython.bint = mm_n1 == 1.0 and mm_n3 == 1.0
    if all_one:
        for k in range(mm_nlay):
            if mm_n2[k] != 1.0:
                all_one = False
                break
    if all_one:
        return 1.0

    d0: cython.double = mm_d[0]
    zout: cython.double = z
    for k in range(1, mm_nlay):
        zout += mm_d[k]

    rq: cython.double = r
    it: cython.int
    beta1: cython.double
    sin_beta1: cython.double
    arg: cython.double
    beta3: cython.double
    rbeta: cython.double
    rdiff: cython.double
    denom: cython.double = ext_t_z0 - z

    if denom == 0.0:
        return C_NAN
    for it in range(40):
        beta1 = c_atan(rq / denom)
        sin_beta1 = c_sin(beta1)

        arg = sin_beta1 * mm_n1 / mm_n3
        if arg > 1.0:
            arg = 1.0
        elif arg < -1.0:
            arg = -1.0
        beta3 = c_asin(arg)

        rbeta = (ext_t_z0 - d0) * c_tan(beta1) - zout * c_tan(beta3)
        for k in range(mm_nlay):
            arg = sin_beta1 * mm_n1 / mm_n2[k]
            if arg > 1.0:
                arg = 1.0
            elif arg < -1.0:
                arg = -1.0
            rbeta += mm_d[k] * c_tan(c_asin(arg))

        rdiff = r - rbeta
        rq += rdiff
        if rdiff < 0.0:
            rdiff = -rdiff
        if rdiff < 0.001:
            return rq / r

    return C_NAN


@cython.ccall
@cython.inline
@cython.boundscheck(False)
@cython.wraparound(False)
def multimed_nlay(
    pos_x: cython.double,
    pos_y: cython.double,
    pos_z: cython.double,
    ext_x0: cython.double,
    ext_y0: cython.double,
    ext_z0: cython.double,
    mm_n1: cython.double,
    mm_n2_0: cython.double,
    mm_n3: cython.double,
    mm_d0: cython.double,
    mm_nlay: cython.int = 1,
    mmf: cython.double = 1.0,
    mm_n2=None,
    mm_d=None,
) -> tuple:
    """Compute radial-shifted Xq, Yq positions.

    Args:
        pos_x, pos_y, pos_z: 3D particle position.
        ext_x0, ext_y0, ext_z0: camera center.
        mm_n1, mm_n2_0, mm_n3: refractive indices.
        mm_d0: glass thickness.
        mm_nlay: number of layers.
        mmf: multimedia factor (pre-computed from LUT, 1.0 means no LUT).

    Returns:
        (Xq, Yq) 2D position on glass surface.
    """
    radial_shift: cython.double = 1.0
    if mmf > 0 and mmf != 1.0:
        radial_shift = mmf
    else:
        radial_shift = multimed_r_nlay_iterative(
            pos_x,
            pos_y,
            pos_z,
            ext_x0,
            ext_y0,
            ext_z0,
            mm_n1,
            mm_n2_0,
            mm_n3,
            mm_d0,
            mm_nlay,
            mm_n2=mm_n2,
            mm_d=mm_d,
        )

    Xq: cython.double = ext_x0 + (pos_x - ext_x0) * radial_shift
    Yq: cython.double = ext_y0 + (pos_y - ext_y0) * radial_shift

    return Xq, Yq


@cython.ccall
@cython.locals(
    zout=cython.double,
    dx=cython.double,
    dy=cython.double,
    r=cython.double,
    rq=cython.double,
    it=cython.int,
    beta1=cython.double,
    sin_beta1=cython.double,
    arg=cython.double,
    beta3=cython.double,
    rbeta=cython.double,
    rdiff=cython.double,
    i=cython.int,
)
@cython.ccall
@cython.exceptval(check=False)
def multimed_r_nlay_iterative(
    pos_x: cython.double,
    pos_y: cython.double,
    pos_z: cython.double,
    ext_x0: cython.double,
    ext_y0: cython.double,
    ext_z0: cython.double,
    mm_n1: cython.double,
    mm_n2_0: cython.double,
    mm_n3: cython.double,
    mm_d0: cython.double,
    mm_nlay: cython.int = 1,
    mm_n2=None,
    mm_d=None,
    n_iter: cython.int = 40,
    tol: cython.double = 0.001,
) -> cython.double:
    """Iteratively compute radial shift factor.

    Args:
        pos_x, pos_y, pos_z: 3D particle position.
        ext_x0, ext_y0, ext_z0: camera center.
        mm_n1, mm_n2_0, mm_n3: refractive indices.
        mm_d0: glass thickness.
        mm_nlay: number of layers.
        mm_d: list of layer thicknesses (defaults to [mm_d0]).
        n_iter: maximum iterations.
        tol: convergence tolerance.

    Returns:
        Radial shift factor (default 1.0 if no solution).
    """
    if mm_n1 == 1.0 and mm_nlay == 1 and mm_n2_0 == 1.0 and mm_n3 == 1.0:
        return 1.0

    if mm_n2 is None:
        mm_n2 = [mm_n2_0]
    if mm_d is None:
        mm_d = [mm_d0]

    zout = pos_z
    for i in range(1, mm_nlay):
        zout += mm_d[i]

    dx = pos_x - ext_x0
    dy = pos_y - ext_y0
    r = c_sqrt(dx * dx + dy * dy)
    rq = r

    for it in range(n_iter):
        beta1 = c_atan(rq / (ext_z0 - pos_z))
        sin_beta1 = c_sin(beta1)

        arg = sin_beta1 * mm_n1 / mm_n3
        if arg > 1.0:
            arg = 1.0
        elif arg < -1.0:
            arg = -1.0
        beta3 = c_asin(arg)

        rbeta = (ext_z0 - mm_d0) * c_tan(beta1) - zout * c_tan(beta3)
        for i in range(mm_nlay):
            arg_i = sin_beta1 * mm_n1 / mm_n2[i]
            if arg_i > 1.0:
                arg_i = 1.0
            elif arg_i < -1.0:
                arg_i = -1.0
            rbeta += mm_d[i] * c_tan(c_asin(arg_i))

        rdiff = r - rbeta
        rq += rdiff

        if abs(rdiff) < tol:
            break
    else:
        return 1.0

    if r != 0:
        return rq / r
    else:
        return 1.0


@cython.ccall
@cython.locals(
    gx=cython.double,
    gy=cython.double,
    gz=cython.double,
    dist_o_glas=cython.double,
    inv_dog=cython.double,
    dot_cam=cython.double,
    dist_cam_glas=cython.double,
    dot_pos=cython.double,
    dist_point_glas=cython.double,
    s_cam=cython.double,
    s_pt=cython.double,
    ext_t_z0=cython.double,
    s_d=cython.double,
    ag_x=cython.double,
    ag_y=cython.double,
    ag_z=cython.double,
    tmp_x=cython.double,
    tmp_y=cython.double,
    tmp_z=cython.double,
)
def trans_cam_point(
    pos: cython.double[:],
    ext_x0: cython.double,
    ext_y0: cython.double,
    ext_z0: cython.double,
    glass_vec_x: cython.double,
    glass_vec_y: cython.double,
    glass_vec_z: cython.double,
    mm_n1: cython.double,
    mm_n2_0: cython.double,
    mm_n3: cython.double,
    mm_d0: cython.double,
) -> tuple:
    """Project global-coordinate points through glass surface."""
    gx, gy, gz = glass_vec_x, glass_vec_y, glass_vec_z
    dist_o_glas = c_sqrt(gx * gx + gy * gy + gz * gz)
    inv_dog = 1.0 / dist_o_glas

    dot_cam = ext_x0 * gx + ext_y0 * gy + ext_z0 * gz
    dist_cam_glas = dot_cam * inv_dog - dist_o_glas - mm_d0

    dot_pos = pos[0] * gx + pos[1] * gy + pos[2] * gz
    dist_point_glas = dot_pos * inv_dog - dist_o_glas

    s_cam = dist_cam_glas * inv_dog
    cross_c = np.array(
        [ext_x0 - gx * s_cam, ext_y0 - gy * s_cam, ext_z0 - gz * s_cam],
        dtype=np.float64,
    )

    s_pt = dist_point_glas * inv_dog
    cross_p = np.array(
        [pos[0] - gx * s_pt, pos[1] - gy * s_pt, pos[2] - gz * s_pt], dtype=np.float64
    )

    ext_t_z0 = dist_cam_glas + mm_d0

    s_d = mm_d0 * inv_dog
    ag_x = cross_c[0] - gx * s_d
    ag_y = cross_c[1] - gy * s_d
    ag_z = cross_c[2] - gz * s_d
    tmp_x = cross_p[0] - ag_x
    tmp_y = cross_p[1] - ag_y
    tmp_z = cross_p[2] - ag_z

    pos_t = np.array(
        [c_sqrt(tmp_x * tmp_x + tmp_y * tmp_y + tmp_z * tmp_z), 0.0, dist_point_glas],
        dtype=np.float64,
    )

    return pos_t, cross_p, cross_c, ext_t_z0


@cython.ccall
@cython.locals(
    gx=cython.double,
    gy=cython.double,
    gz=cython.double,
    n_gl=cython.double,
    inv_ngl=cython.double,
    s_d=cython.double,
    ag_x=cython.double,
    ag_y=cython.double,
    ag_z=cython.double,
    tmp_x=cython.double,
    tmp_y=cython.double,
    tmp_z=cython.double,
    n_ve=cython.double,
    s_z=cython.double,
    px=cython.double,
    py=cython.double,
    pz=cython.double,
    s_x=cython.double,
)
def back_trans_point(
    pos_t: cython.double[:],
    cross_p: cython.double[:],
    cross_c: cython.double[:],
    glass_vec_x: cython.double,
    glass_vec_y: cython.double,
    glass_vec_z: cython.double,
    mm_n1: cython.double,
    mm_n2_0: cython.double,
    mm_n3: cython.double,
    mm_d0: cython.double,
) -> object:
    """Transform from local coordinates back to global 3D space."""
    gx, gy, gz = glass_vec_x, glass_vec_y, glass_vec_z
    n_gl = c_sqrt(gx * gx + gy * gy + gz * gz)
    inv_ngl = 1.0 / n_gl

    s_d = mm_d0 * inv_ngl
    ag_x = cross_c[0] - gx * s_d
    ag_y = cross_c[1] - gy * s_d
    ag_z = cross_c[2] - gz * s_d

    tmp_x = cross_p[0] - ag_x
    tmp_y = cross_p[1] - ag_y
    tmp_z = cross_p[2] - ag_z
    n_ve = c_sqrt(tmp_x * tmp_x + tmp_y * tmp_y + tmp_z * tmp_z)

    s_z = -pos_t[2] * inv_ngl
    px = ag_x - gx * s_z
    py = ag_y - gy * s_z
    pz = ag_z - gz * s_z

    if n_ve > 0:
        s_x = -pos_t[0] / n_ve
        px -= tmp_x * s_x
        py -= tmp_y * s_x
        pz -= tmp_z * s_x

    return np.array([px, py, pz], dtype=np.float64)


@cython.ccall
def move_along_ray(
    glob_Z: cython.double,
    vertex: cython.double[:],
    direct: cython.double[:],
) -> object:
    """Find point along ray at given global Z value."""
    x: cython.double = vertex[0] + (glob_Z - vertex[2]) * direct[0] / direct[2]
    y: cython.double = vertex[1] + (glob_Z - vertex[2]) * direct[1] / direct[2]
    return np.array([x, y, glob_Z], dtype=np.float64)


@cython.cfunc
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nogil
@cython.exceptval(check=False)
def _mmlut_lookup_core(
    tx: cython.double,
    ty: cython.double,
    tz: cython.double,
    mmlut_nr: cython.int,
    mmlut_nz: cython.int,
    mmlut_rw: cython.double,
    mmlut_data: cython.double[:],
) -> cython.double:
    """Single source of truth for the MMLUT bilinear lookup.

    Takes already-relative coordinates (tx, ty, tz = pos - origin) and
    returns the interpolated multimedia factor, or 0.0 when the point falls
    outside the table (or the cell was marked invalid at build time) so the
    caller falls back to the iterative Snell solve. Callers must test
    ``mmf > 0`` for validity — a legitimate factor of exactly 1.0 is a hit,
    not a miss. All inlined copies in imgcoord/track/track_kernels_*
    delegate here.
    """
    sz: cython.double = tz / mmlut_rw
    iz: cython.int = int(sz)
    sz -= iz
    if sz < 0.0:
        # int() truncates toward zero; floor the depth index so a point just
        # below the LUT grid (tz in [-rw, 0)) lands in cell -1, gets rejected by
        # the bounds check below, and falls back to the iterative solve instead
        # of extrapolating with a negative interpolation weight.
        iz = iz - 1
        sz = sz + 1.0

    R: cython.double = c_sqrt(tx * tx + ty * ty)
    sr: cython.double = R / mmlut_rw
    ir: cython.int = int(sr)
    sr -= ir

    # Bilinear interpolation needs the 4 cell corners
    # (ir,iz)..(ir+1,iz+1) to be valid grid indices, i.e. ir+1 <= nr-1 and
    # iz+1 <= nz-1. data has exactly nr*nz elements (indices 0..nr*nz-1).
    # Points outside the LUT cells return 0.0 so the caller falls back to the
    # iterative solve.
    if ir < 0 or ir + 1 > mmlut_nr - 1:
        return 0.0
    if iz < 0 or iz + 1 > mmlut_nz - 1:
        return 0.0

    v4_0: cython.int = ir * mmlut_nz + iz
    v4_1: cython.int = ir * mmlut_nz + (iz + 1)
    v4_2: cython.int = (ir + 1) * mmlut_nz + iz
    v4_3: cython.int = (ir + 1) * mmlut_nz + (iz + 1)

    mmf: cython.double = (
        mmlut_data[v4_0] * (1.0 - sr) * (1.0 - sz)
        + mmlut_data[v4_1] * (1.0 - sr) * sz
        + mmlut_data[v4_2] * sr * (1.0 - sz)
        + mmlut_data[v4_3] * sr * sz
    )

    if mmf != mmf:  # NaN cell(s): invalid at build time -> caller falls back
        return 0.0
    return mmf


def get_mmf_from_mmlut(
    pos: cython.double[:],
    mmlut_origin: cython.double[:],
    mmlut_nr: cython.int,
    mmlut_nz: cython.int,
    mmlut_rw: cython.double,
    mmlut_data: cython.double[:],
) -> cython.double:
    """Get multimedia factor from look-up table via bilinear interpolation."""
    tx: cython.double = pos[0] - mmlut_origin[0]
    ty: cython.double = pos[1] - mmlut_origin[1]
    tz: cython.double = pos[2] - mmlut_origin[2]
    return _mmlut_lookup_core(tx, ty, tz, mmlut_nr, mmlut_nz, mmlut_rw, mmlut_data)


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def _mmlut_lookup_batch_core(
    positions: cython.double[:, :],
    mmlut_origin: cython.double[:],
    mmlut_nr: cython.int,
    mmlut_nz: cython.int,
    mmlut_rw: cython.double,
    mmlut_data: cython.double[:],
    out: cython.double[:],
) -> cython.void:
    # Read-only table, indexed writes: embarrassingly parallel. Runs serial
    # unless the extension was built with OpenMP (OPENPTV_OPENMP=1, setup.py);
    # prange degrades to a plain range in the pure-Python fallback.
    i: cython.int
    for i in prange(positions.shape[0], schedule="static"):
        out[i] = _mmlut_lookup_core(
            positions[i, 0] - mmlut_origin[0],
            positions[i, 1] - mmlut_origin[1],
            positions[i, 2] - mmlut_origin[2],
            mmlut_nr,
            mmlut_nz,
            mmlut_rw,
            mmlut_data,
        )


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def get_mmf_from_mmlut_batch(
    positions: cython.double[:, :],
    mmlut_origin: cython.double[:],
    mmlut_nr: cython.int,
    mmlut_nz: cython.int,
    mmlut_rw: cython.double,
    mmlut_data: cython.double[:],
    out: cython.double[:] = None,
):
    """Vectorized / batch evaluation of MMLUT bilinear interpolation over N 3D points.

    Args:
        positions: (N, 3) float64 array of 3D points.
        mmlut_origin: (3,) float64 array of origin coordinates.
        mmlut_nr: number of radial grid points.
        mmlut_nz: number of depth grid points.
        mmlut_rw: grid cell size.
        mmlut_data: (nr * nz,) float64 lookup table array.
        out: Optional (N,) float64 array for output. If None, allocates a new array.

    Returns:
        (N,) float64 array of multimedia factors.
    """
    n: cython.int = positions.shape[0]
    result = np.empty(n, dtype=np.float64) if out is None else out
    res_mv: cython.double[:] = result

    _mmlut_lookup_batch_core(
        positions, mmlut_origin, mmlut_nr, mmlut_nz, mmlut_rw, mmlut_data, res_mv
    )

    return result


def _corner_ray_extremes(x_px, y_px, cpar, c, mm, Zmin, Zmax):
    """Ray-trace one image corner through camera `c` and return its (X, Y)
    ground position at Zmin and Zmax.

    A camera whose pose puts this corner ray past the glass/water critical
    angle (total internal reflection) makes ray_tracing legitimately return
    NaN for that Z; such entries are omitted rather than returned, since a
    NaN seed would poison every later min/max comparison in the caller.
    """
    from .ray_tracing import ray_tracing
    from .trafo import correct_brown_affin, pixel_to_metric

    ap = c.added_par
    x, y = pixel_to_metric(x_px, y_px, cpar)
    x -= c.int_par.xh
    y -= c.int_par.yh

    x, y = correct_brown_affin(
        x, y, ap.k1, ap.k2, ap.k3, ap.p1, ap.p2, ap.scx, ap.she
    )

    pos, a = ray_tracing(
        x,
        y,
        c.ext_par.dm,
        c.ext_par.x0,
        c.ext_par.y0,
        c.ext_par.z0,
        c.int_par.cc,
        c.glass_par.vec_x,
        c.glass_par.vec_y,
        c.glass_par.vec_z,
        mm.n1,
        mm.n2[0],
        mm.n3,
        mm.d[0],
    )

    extremes = []
    for Z in (Zmin, Zmax):
        X = pos[0] + (Z - pos[2]) * a[0] / a[2]
        Y = pos[1] + (Z - pos[2]) * a[1] / a[2]
        if np.isfinite(X) and np.isfinite(Y):
            extremes.append((X, Y))
    return extremes


def volumedimension(vpar, cpar, cal):
    """Find measurement volume limits in 3D space.

    Matches C volumedimension exactly.

    Args:
        vpar: VolumePar with X_lay, Zmin_lay, Zmax_lay.
        cpar: ControlPar with imx, imy, pix_x, pix_y, chfield, mm.
        cal: list of Calibration objects.

    Returns:
        (xmax, xmin, ymax, ymin, zmax, zmin) volume bounds.
    """
    xc = [0.0, float(cpar.imx)]
    yc = [0.0, float(cpar.imy)]

    Zmin = vpar.Zmin_lay[0]
    Zmax = vpar.Zmax_lay[0]
    if vpar.Zmin_lay[1] < Zmin:
        Zmin = vpar.Zmin_lay[1]
    if vpar.Zmax_lay[1] > Zmax:
        Zmax = vpar.Zmax_lay[1]

    xmin = xmax = 0.0
    ymin = ymax = 0.0
    first = True
    mm = cpar.mm

    for i_cam in range(cpar.num_cams):
        c = cal[i_cam]
        for i, j in product(range(2), range(2)):
            for X, Y in _corner_ray_extremes(xc[i], yc[j], cpar, c, mm, Zmin, Zmax):
                if first:
                    xmin = xmax = X
                    ymin = ymax = Y
                    first = False
                else:
                    if X > xmax:
                        xmax = X
                    if X < xmin:
                        xmin = X
                    if Y > ymax:
                        ymax = Y
                    if Y < ymin:
                        ymin = Y

    return xmax, xmin, ymax, ymin, Zmax, Zmin


def _set_axis_row(data, nr, nz):
    """Replace the LUT's R = 0 row by the r -> 0 limit of the radial factor.

    The iterative solve returns its placeholder 1.0 at r == 0 (the factor
    multiplies r there, so any value is exact for that point), but the table
    interpolates across the first radial cell and was pulled toward 1.0. The
    factor is even in r, f = a + b r^2 + O(r^4), so f(0) = (4 f(rw) - f(2 rw))/3.
    Idempotent, so it is also safe on tables read back from a store.
    """
    if nr >= 3:
        data[0:nz] = (4.0 * data[nz : 2 * nz] - data[2 * nz : 3 * nz]) / 3.0
    elif nr == 2:
        data[0:nz] = data[nz : 2 * nz]
    return data


MMLUT_DEFAULT_TOL_PX = 0.002
MMLUT_RW_MIN = 0.25
MMLUT_RW_MAX = 16.0
# Hard cap on table size when refining: beyond this the lookup cache cost
# outweighs the accuracy gain; the achieved error is recorded honestly in
# MmLut.max_err_px instead of refining indefinitely.
MMLUT_MAX_CELLS = 300_000


def _mmlut_validation_points(vpar, corner_pts=(), n_random=600, seed=20261211):
    """Deterministic sample points for validating an MmLut table.

    The image-corner frustum points (at the volume depth extremes, where
    interpolation error is largest) plus seeded uniform points in the
    volume bounding box.
    """
    x_lay = np.asarray(vpar.X_lay, dtype=np.float64)
    xmin, xmax = float(x_lay[0]), float(x_lay[1])
    if len(x_lay) >= 4:
        ymin, ymax = float(x_lay[2]), float(x_lay[3])
    else:
        ymin, ymax = xmin, xmax
    lo = np.array([xmin, ymin, float(np.min(vpar.Zmin_lay))])
    hi = np.array([xmax, ymax, float(np.max(vpar.Zmax_lay))])
    rng = np.random.default_rng(seed)
    pts = [rng.uniform(lo, hi, size=(n_random, 3))] if n_random else []
    if len(corner_pts):
        pts.append(np.asarray(corner_pts, dtype=np.float64))
    return np.vstack(pts) if pts else np.empty((0, 3))


def _validate_mmlut(cal, cpar, pts) -> float:
    """Max projection error [px] of cal's current MmLut vs the iterative solve.

    Compares full projections with the table installed and with it removed
    (the exact fallback path), so it measures table interpolation error only.
    Returns inf when no table is installed or any value is non-finite.
    """
    from .imgcoord import img_coord_batch

    saved = cal.mmlut.data
    if saved is None or len(pts) == 0:
        return float("inf")
    xy_lut = img_coord_batch(pts, cal, cpar.mm)
    cal.mmlut.data = None
    try:
        xy_ref = img_coord_batch(pts, cal, cpar.mm)
    finally:
        cal.mmlut.data = saved
    err = np.maximum(
        np.abs(xy_lut[:, 0] - xy_ref[:, 0]) / cpar.pix_x,
        np.abs(xy_lut[:, 1] - xy_ref[:, 1]) / cpar.pix_y,
    )
    if not np.all(np.isfinite(err)):
        return float("inf")
    return float(np.max(err)) if len(err) else float("inf")


def init_mmlut(vpar, cpar, cal, rw=None, tol_px=MMLUT_DEFAULT_TOL_PX, n_validate=600):
    """Initialize multimedia look-up table for a single camera.

    Translates C init_mmlut from lib/src/multimed.c.

    Args:
        vpar: VolumePar with Zmin_lay, Zmax_lay.
        cpar: ControlPar with imx, imy, pix_x, pix_y, chfield, mm.
        cal: Calibration object. Modified in-place (mmlut populated).
        rw: grid spacing [mm]. None (default) picks it adaptively from the
            rig geometry (image-corner frustum extent and axial extent in
            glass coordinates), then builds and *validates* the table
            against the iterative solve: halving rw while the max error
            exceeds ``tol_px``, then coarsening by ×2 while it stays within
            tolerance. Weak-refraction rigs therefore land on a coarser,
            cheaper grid than the historical fixed 2 mm; strong rigs refine
            below it. The chosen spacing and measured error are recorded in
            ``cal.mmlut.rw`` / ``cal.mmlut.max_err_px``.
        tol_px: validation tolerance [px] for the adaptive choice.
        n_validate: number of random validation points (plus frustum corners).

    Returns:
        The modified Calibration object.
    """
    from .ray_tracing import ray_tracing
    from .trafo import correct_brown_affin, pixel_to_metric

    xc = [0.0, float(cpar.imx)]
    yc = [0.0, float(cpar.imy)]

    Zmin = vpar.Zmin_lay[0]
    Zmax = vpar.Zmax_lay[0]
    if vpar.Zmin_lay[1] < Zmin:
        Zmin = vpar.Zmin_lay[1]
    if vpar.Zmax_lay[1] > Zmax:
        Zmax = vpar.Zmax_lay[1]

    Zmin_t = Zmin
    Zmax_t = Zmax
    Rmax = 0.0
    corner_pts = []

    # cal_t starts as copy of cal's exterior
    cal_t_x0 = cal.ext_par.x0
    cal_t_y0 = cal.ext_par.y0
    cal_t_z0 = cal.ext_par.z0

    for i in range(2):
        for j in range(2):
            x, y = pixel_to_metric(
                xc[i],
                yc[j],
                cpar.imx,
                cpar.imy,
                cpar.pix_x,
                cpar.pix_y,
                cpar.chfield,
            )
            x -= cal.int_par.xh
            y -= cal.int_par.yh

            x, y = correct_brown_affin(
                x,
                y,
                cal.added_par.k1,
                cal.added_par.k2,
                cal.added_par.k3,
                cal.added_par.p1,
                cal.added_par.p2,
                cal.added_par.scx,
                cal.added_par.she,
            )

            pos, a = ray_tracing(
                x,
                y,
                cal.ext_par.dm,
                cal.ext_par.x0,
                cal.ext_par.y0,
                cal.ext_par.z0,
                cal.int_par.cc,
                cal.glass_par.vec_x,
                cal.glass_par.vec_y,
                cal.glass_par.vec_z,
                cpar.mm.n1,
                cpar.mm.n2[0],
                cpar.mm.n3,
                cpar.mm.d[0],
            )

            xyz = move_along_ray(Zmin, pos, a)
            corner_pts.append(np.asarray(xyz, dtype=np.float64))
            xyz_t, cross_p, cross_c, ext_t_z0 = trans_cam_point(
                xyz,
                cal.ext_par.x0,
                cal.ext_par.y0,
                cal.ext_par.z0,
                cal.glass_par.vec_x,
                cal.glass_par.vec_y,
                cal.glass_par.vec_z,
                cpar.mm.n1,
                cpar.mm.n2[0],
                cpar.mm.n3,
                cpar.mm.d[0],
            )
            cal_t_x0 = 0.0
            cal_t_y0 = 0.0
            cal_t_z0 = ext_t_z0

            if xyz_t[2] < Zmin_t:
                Zmin_t = xyz_t[2]
            if xyz_t[2] > Zmax_t:
                Zmax_t = xyz_t[2]

            R = c_sqrt((xyz_t[0] - cal_t_x0) ** 2 + (xyz_t[1] - cal_t_y0) ** 2)
            if R > Rmax:
                Rmax = R

            xyz = move_along_ray(Zmax, pos, a)
            corner_pts.append(np.asarray(xyz, dtype=np.float64))
            xyz_t, cross_p, cross_c, ext_t_z0 = trans_cam_point(
                xyz,
                cal.ext_par.x0,
                cal.ext_par.y0,
                cal.ext_par.z0,
                cal.glass_par.vec_x,
                cal.glass_par.vec_y,
                cal.glass_par.vec_z,
                cpar.mm.n1,
                cpar.mm.n2[0],
                cpar.mm.n3,
                cpar.mm.d[0],
            )
            cal_t_x0 = 0.0
            cal_t_y0 = 0.0
            cal_t_z0 = ext_t_z0

            if xyz_t[2] < Zmin_t:
                Zmin_t = xyz_t[2]
            if xyz_t[2] > Zmax_t:
                Zmax_t = xyz_t[2]

            R = c_sqrt((xyz_t[0] - cal_t_x0) ** 2 + (xyz_t[1] - cal_t_y0) ** 2)
            if R > Rmax:
                Rmax = R

    # --- build at a given spacing (table padded by 2 cells on every side so
    # in-volume points do not fall through to the iterative solve) ----------
    def _build(rw_try):
        margin = 2.0 * rw_try
        rmax_b = np.ceil(Rmax / rw_try) * rw_try + margin
        zmin_b = np.floor(Zmin_t / rw_try) * rw_try - margin
        zmax_b = np.ceil(Zmax_t / rw_try) * rw_try + margin
        nr_b = int(rmax_b / rw_try + 1)
        nz_b = int((zmax_b - zmin_b) / rw_try + 1)
        if cpar.mm.nlay == 1:
            from .track_kernels import (
                init_mmlut_data_fast as _init_mmlut_data_fast,
            )
            data_b = _init_mmlut_data_fast(
                nr_b,
                nz_b,
                rw_try,
                cal_t_x0,
                cal_t_y0,
                cal_t_z0,
                zmin_b,
                cpar.mm.n1,
                cpar.mm.n2[0],
                cpar.mm.n3,
                cpar.mm.d[0],
            )
        else:
            n2_arr = np.ascontiguousarray(cpar.mm.n2[: cpar.mm.nlay], dtype=np.float64)
            d_arr = np.ascontiguousarray(cpar.mm.d[: cpar.mm.nlay], dtype=np.float64)
            from .track_kernels import (
                init_mmlut_data_nlay_fast as _init_mmlut_data_nlay_fast,
            )
            data_b = _init_mmlut_data_nlay_fast(
                nr_b,
                nz_b,
                rw_try,
                cal_t_x0,
                cal_t_y0,
                cal_t_z0,
                zmin_b,
                cpar.mm.n1,
                cpar.mm.n3,
                n2_arr,
                d_arr,
                cpar.mm.nlay,
            )
        return _set_axis_row(data_b, nr_b, nz_b), nr_b, nz_b, zmin_b

    def _install(rw_try, built):
        data_b, nr_b, nz_b, zmin_b = built
        cal.mmlut.origin = np.array([cal_t_x0, cal_t_y0, zmin_b], dtype=np.float64)
        cal.mmlut.nr = nr_b
        cal.mmlut.nz = nz_b
        cal.mmlut.rw = float(rw_try)
        cal.mmlut.data = data_b

    val_pts = _mmlut_validation_points(vpar, corner_pts, n_random=n_validate)

    # An existing table is kept only if it still validates against the
    # current calibration (callers that mutated parameters without
    # invalidating, or a table cached from an older calibration).
    if cal.mmlut.data is not None and rw is None:
        err = _validate_mmlut(cal, cpar, val_pts)
        cal.mmlut.max_err_px = err
        if err <= tol_px:
            return cal
        cal.mmlut.data = None

    if rw is not None:
        rw_try = float(rw)
        _install(rw_try, _build(rw_try))
        cal.mmlut.max_err_px = _validate_mmlut(cal, cpar, val_pts)
        return cal

    extent = min(Rmax, Zmax_t - Zmin_t)
    rw_try = float(np.clip(extent / 48.0, 0.5, 8.0)) if extent > 0 else 2.0
    built = _build(rw_try)
    _install(rw_try, built)
    err = _validate_mmlut(cal, cpar, val_pts)
    while err > tol_px and rw_try > MMLUT_RW_MIN:
        finer = max(MMLUT_RW_MIN, rw_try / 2.0)
        est_cells = ((Rmax + 4.0 * finer) / finer) * ((Zmax_t - Zmin_t + 4.0 * finer) / finer)
        if est_cells > MMLUT_MAX_CELLS:
            break
        rw_try = finer
        built = _build(rw_try)
        _install(rw_try, built)
        err = _validate_mmlut(cal, cpar, val_pts)
    while rw_try * 2.0 <= MMLUT_RW_MAX:
        cand_rw = rw_try * 2.0
        cand = _build(cand_rw)
        _install(cand_rw, cand)
        cand_err = _validate_mmlut(cal, cpar, val_pts)
        if cand_err <= tol_px:
            rw_try, built, err = cand_rw, cand, cand_err
        else:
            break
    _install(rw_try, built)
    cal.mmlut.max_err_px = err
    return cal


def prepare_mmluts(
    vpar,
    cpar,
    cals,
    store: Any | None = None,
    n_workers: int | None = None,
    rw=None,
    tol_px=MMLUT_DEFAULT_TOL_PX,
) -> None:
    """Build the multimedia LUT for every camera that lacks one in parallel.

    This is the explicit "init at run start" that lets the whole pipeline
    (correspondences, 3D determination, sequence, tracking) use the fast
    bilinear LUT instead of the iterative Snell solve on every projection.

    - No-op for all-air setups (n1 == n2 == n3 == 1.0): the iterative solve
      already short-circuits to 1.0, so a LUT would only add overhead.
    - Idempotent: cameras whose LUT is already initialized are skipped, so it
      is safe to call at several pipeline entry points.
    - Persistent Store Caching: If a RunStore is provided and has cached MMLUT
      tables, loads them only after validating against the current
      calibration (a table cached from an older calibration is rejected and
      rebuilt). Otherwise writes computed tables to store.
    - Multi-camera parallel: initializes multiple cameras concurrently using a thread pool.
    - ``rw``/``tol_px`` are forwarded to :func:`init_mmlut` (adaptive spacing
      by default; see there).
    """
    from concurrent.futures import ThreadPoolExecutor

    mm = cpar.mm
    n2_0 = mm.n2[0] if hasattr(mm.n2, "__getitem__") else mm.n2
    if mm.n1 == 1.0 and n2_0 == 1.0 and mm.n3 == 1.0:
        return

    # Check if we can reload from store first
    if store is not None and hasattr(store, "has_mmlut"):
        for i, cal in enumerate(cals):
            if not cal.mmlut.is_initialized and store.has_mmlut(i):
                cached = store.read_mmlut(i)
                if cached is not None:
                    nr, nz, rw, origin, data = cached
                    cal.mmlut.nr = nr
                    cal.mmlut.nz = nz
                    cal.mmlut.rw = rw
                    cal.mmlut.origin = origin
                    # tables cached before the axis-row fix still hold 1.0
                    cal.mmlut.data = _set_axis_row(data, nr, nz)

    # Validate store-loaded tables against the current calibration: the store
    # keys tables by camera index only, so a recalibration in the same store
    # would otherwise silently reuse a stale table.
    val_pts = _mmlut_validation_points(vpar, (), n_random=400)
    for cal in cals:
        if cal.mmlut.is_initialized:
            err = _validate_mmlut(cal, cpar, val_pts)
            cal.mmlut.max_err_px = err
            if err > tol_px:
                cal.mmlut.data = None
                cal.mmlut.max_err_px = -1.0

    uninit_cals = [(i, cal) for i, cal in enumerate(cals) if not cal.mmlut.is_initialized]
    if not uninit_cals:
        return

    if len(uninit_cals) == 1:
        init_mmlut(vpar, cpar, uninit_cals[0][1], rw=rw, tol_px=tol_px)
    else:
        max_workers = (
            min(len(uninit_cals), os.cpu_count() or 1)
            if n_workers is None
            else max(1, n_workers)
        )
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(init_mmlut, vpar, cpar, cal, rw, tol_px)
                for _, cal in uninit_cals
            ]
            for fut in futures:
                fut.result()

    # Write newly initialized tables to store if available
    if store is not None and hasattr(store, "write_mmlut"):
        for i, cal in uninit_cals:
            if cal.mmlut.is_initialized and cal.mmlut.data is not None:
                store.write_mmlut(
                    i,
                    cal.mmlut.nr,
                    cal.mmlut.nz,
                    cal.mmlut.rw,
                    cal.mmlut.origin,
                    cal.mmlut.data,
                )


def is_compiled() -> bool:
    """Return whether this module is compiled to C."""
    return cython.compiled


