"""What the disparity cannot see: the changes of the cameras that move or deform the 3D volume
without changing any reprojection residual.

If every camera mapping ``f_c`` is replaced by ``f_c o T^-1`` for some transformation ``T`` of space,
every triangulated point becomes ``T(X)`` and every disparity stays exactly the same. Such a ``T`` is
invisible to self-calibration whenever the new mappings can still be written with the camera model:

- pinhole cameras with fixed interior: rigid motions and a uniform scale (7 degrees of freedom);
- with free focal length, principal point and lens terms: more, and some only *nearly* invisible
  (they cost a little disparity for a large motion of the volume);
- a free polynomial mapping per camera (Soloff): most smooth deformations of the volume.

:func:`frame_error` splits a 3D error into what a frame change explains and what it does not;
:func:`weak_modes` finds, for a rig and a set of free camera parameters, the camera changes that move
the volume most for the least disparity.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

#: camera parameter -> (getter, setter, finite-difference step, unit)
_PARAMS: dict[str, tuple] = {
    "x0": (lambda c: c.get_pos()[0], lambda c, v: c.set_pos([v, *c.get_pos()[1:]]), 1e-2, "mm"),
    "y0": (lambda c: c.get_pos()[1], lambda c, v: c.set_pos([c.get_pos()[0], v, c.get_pos()[2]]), 1e-2, "mm"),
    "z0": (lambda c: c.get_pos()[2], lambda c, v: c.set_pos([*c.get_pos()[:2], v]), 1e-2, "mm"),
    "omega": (lambda c: c.get_angles()[0], lambda c, v: c.set_angles([v, *c.get_angles()[1:]]), 1e-5, "rad"),
    "phi": (lambda c: c.get_angles()[1], lambda c, v: c.set_angles([c.get_angles()[0], v, c.get_angles()[2]]), 1e-5, "rad"),
    "kappa": (lambda c: c.get_angles()[2], lambda c, v: c.set_angles([*c.get_angles()[:2], v]), 1e-5, "rad"),
    "cc": (lambda c: c.int_par.cc, lambda c, v: setattr(c.int_par, "cc", v), 1e-3, "mm"),
    "xh": (lambda c: c.int_par.xh, lambda c, v: setattr(c.int_par, "xh", v), 1e-4, "mm"),
    "yh": (lambda c: c.int_par.yh, lambda c, v: setattr(c.int_par, "yh", v), 1e-4, "mm"),
    "k1": (lambda c: c.added_par.k1, lambda c, v: setattr(c.added_par, "k1", v), 1e-6, ""),
    "k2": (lambda c: c.added_par.k2, lambda c, v: setattr(c.added_par, "k2", v), 1e-8, ""),
    "p1": (lambda c: c.added_par.p1, lambda c, v: setattr(c.added_par, "p1", v), 1e-6, ""),
    "p2": (lambda c: c.added_par.p2, lambda c, v: setattr(c.added_par, "p2", v), 1e-6, ""),
}

#: the free parameters of the self-calibration variants compared
MODELS = {
    "exterior": ("x0", "y0", "z0", "omega", "phi", "kappa"),
    "exterior + principal point": ("x0", "y0", "z0", "omega", "phi", "kappa", "xh", "yh"),
    "exterior + interior + lens (openptv2 selfcal)": ("x0", "y0", "z0", "omega", "phi", "kappa", "xh", "yh",
                                                    "k1", "k2", "p1", "p2"),
    "all incl. focal length": ("x0", "y0", "z0", "omega", "phi", "kappa", "cc", "xh", "yh", "k1", "k2", "p1", "p2"),
}


def _fit(found: np.ndarray, truth: np.ndarray, kind: str) -> np.ndarray:
    """``found`` mapped onto ``truth`` by the best transformation of ``kind`` (rigid, similarity, affine)."""
    if kind == "affine":
        design = np.c_[found, np.ones(len(found))]
        return np.asarray(design @ np.linalg.lstsq(design, truth, rcond=None)[0])
    mf, mt = found.mean(axis=0), truth.mean(axis=0)
    a, b = found - mf, truth - mt
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1, 1, d]) @ vt
    scale = (s * [1, 1, d]).sum() / (a**2).sum() if kind == "similarity" else 1.0
    return np.asarray(scale * a @ rot + mt)


@dataclass
class FrameError:
    """A 3D error [um, RMS] split by what explains it."""

    total: float
    after_rigid: float  # what a shift and rotation of the whole volume does not explain
    after_similarity: float  # ... and a uniform scale
    after_affine: float  # ... and any linear deformation: the shape error
    scale: float  # the uniform scale of found against truth

    def text(self) -> str:
        return (f"total {self.total:.1f} um; without shift+rotation {self.after_rigid:.1f}; without scale "
                f"{self.after_similarity:.1f}; without linear deformation {self.after_affine:.1f} "
                f"(scale {self.scale:.5f})")


def frame_error(found: np.ndarray, truth: np.ndarray) -> FrameError:
    ok = np.isfinite(found).all(axis=1) & np.isfinite(truth).all(axis=1)
    found, truth = np.asarray(found)[ok], np.asarray(truth)[ok]

    def rms(x: np.ndarray) -> float:
        return 1e3 * float(np.sqrt(np.mean(np.sum((x - truth) ** 2, axis=1))))

    a, b = found - found.mean(0), truth - truth.mean(0)
    return FrameError(rms(found), rms(_fit(found, truth, "rigid")), rms(_fit(found, truth, "similarity")),
                      rms(_fit(found, truth, "affine")), float(np.sqrt((b**2).sum() / (a**2).sum())))


@dataclass
class Mode:
    """One way the cameras can change: how far it moves the volume per pixel of disparity it costs."""

    um_per_px: float  # RMS 3D motion of the points [um] per RMS disparity [px]; inf: invisible
    motion: FrameError  # the 3D motion of a change scaled to 100 um RMS, split as for an error
    largest: list  # the camera parameters that make up most of it


def _triangulate(px: np.ndarray, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    from openptv2.loco import pixels_to_flat
    from openptv2.orientation import point_positions

    flat = np.stack([pixels_to_flat(px[:, c], cals[c], cpar) for c in range(len(cals))], axis=1)
    return np.asarray(point_positions(flat, cpar, cals, vpar, method="lsq")[0], float)


def _project(pts: np.ndarray, cals: list, cpar: Any) -> np.ndarray:
    from openptv2.loco import project_pixels

    return np.stack([project_pixels(pts, c, cpar) for c in cals], axis=1)


def weak_modes(cals: list, cpar: Any, vpar: Any, points: np.ndarray, free: tuple, observed: np.ndarray | None = None,
               count: int = 6) -> tuple[list[Mode], np.ndarray]:
    """The camera changes (of the parameters ``free``, in every camera) that move the triangulated
    volume most per pixel of disparity they cost, at the cameras ``cals``. ``observed``: the pixels
    of ``points`` (default: their projections, a consistent calibration). Returns the ``count``
    weakest modes and the full spectrum (um per px, descending)."""
    cals = [copy.deepcopy(c) for c in cals]
    obs = _project(points, cals, cpar) if observed is None else observed
    ok = np.isfinite(obs).all(axis=(1, 2))
    obs = obs[ok]
    base_x = _triangulate(obs, cals, cpar, vpar)
    base_d = (obs - _project(base_x, cals, cpar)).reshape(len(obs), -1)
    columns, labels, jd, jx = [], [], [], []
    for c in range(len(cals)):
        for name in free:
            get, set_, step, _unit = _PARAMS[name]
            trial = [copy.deepcopy(k) for k in cals]
            set_(trial[c], get(trial[c]) + step)
            trial[c].invalidate_mmlut()
            x = _triangulate(obs, trial, cpar, vpar)
            d = (obs - _project(x, trial, cpar)).reshape(len(obs), -1)
            jx.append(((x - base_x) / step).ravel())
            jd.append(((d - base_d) / step).ravel())
            labels.append(f"cam{c + 1}.{name}")
            columns.append(step)
    jx_m, jd_m = np.array(jx).T, np.array(jd).T
    good = np.isfinite(jd_m).all(axis=1)
    jd_m = jd_m[good]
    # normalise the columns so that the problem is well scaled, then solve
    # max |Jx v|^2 / |Jd v|^2 as a generalised eigenproblem in the column space of Jd
    norm = np.linalg.norm(jx_m, axis=0) + 1e-30
    jx_n, jd_n = jx_m / norm, jd_m / norm
    u, s, vt = np.linalg.svd(jd_n, full_matrices=False)
    null = s < s[0] * 1e-7
    # whiten by Jd: v = V S^-1 w, then the ratio is |Jx V S^-1 w|^2 / |w|^2 on the non-null part
    v_visible = vt[~null].T / s[~null]
    mx = jx_n @ v_visible
    _u2, s2, vt2 = np.linalg.svd(mx, full_matrices=False)
    n_pts, n_d = len(obs), int(good.sum())
    # RMS 3D motion per point [um] over RMS disparity per observed coordinate [px]
    to_ratio = 1e3 * np.sqrt(n_d / n_pts)
    spectrum = np.concatenate([np.full(int(null.sum()), np.inf), s2 * to_ratio])
    vectors = [vt[i] for i in np.flatnonzero(null)] + [v_visible @ vt2[i] / np.linalg.norm(v_visible @ vt2[i])
                                                       for i in range(len(s2))]
    modes = []
    for ratio, vec in list(zip(spectrum, vectors))[:count]:
        motion = (jx_n @ vec).reshape(-1, 3)
        motion *= 0.1 / np.sqrt(np.mean(np.sum(motion**2, axis=1)))  # 100 um RMS
        weights = np.abs(vec) / np.abs(vec).sum()
        largest = [f"{labels[i]} {100 * weights[i]:.0f} %" for i in np.argsort(weights)[::-1][:4]]
        modes.append(Mode(float(ratio), frame_error(base_x + motion, base_x), largest))
    return modes, spectrum
