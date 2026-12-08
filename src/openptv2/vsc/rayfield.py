"""Twist 4: a smooth correction of every pixel's ray on top of the refractive camera model
(docs/plans/2026-12-08-calibration-twists.md).

A correction in pixels (camera parameters, a distortion polynomial, a disparity map) moves a ray the same way at
every depth, so it cannot repair an error whose effect depends on depth. Here the ray that the camera model gives for
a pixel, an origin ``o`` on the window and a direction ``d``, gets a polynomial correction in the pixel coordinates of
both: ``o -> o + a1 e1 + a2 e2`` and ``d -> d + (b1 e1 + b2 e2) / T`` (``e1, e2`` perpendicular to ``d``, ``T`` a typical
distance so that ``a`` and ``b`` are both millimetres at the particles).

The distance of a point ``X`` from the corrected ray is linear in ``X`` and in the coefficients, so the coefficients of
all cameras are one linear least-squares problem: tracer points (unknown ``X``, eliminated) make the rays meet, and
points of known position (a calibration block, ``anchors``) tie them to the world. A weak prior keeps the directions
that neither sees at zero.

    uv run python -m openptv2.vsc.rayfield --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import io
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from openptv2.algorithms.ray_tracing import ray_tracing_batch
from openptv2.loco import pixels_to_flat
from openptv2.vsc import benchmark as bench
from openptv2.vsc.anchors import Anchors
from openptv2.vsc.frame import frame_error


@dataclass
class RayField:
    cals: list
    cpar: Any
    degree: int
    coef: np.ndarray  # (C, 4, K): a1, a2, b1, b2 as polynomials of the pixel position
    distance: float = 300.0  # T [mm]

    def terms(self, px: np.ndarray) -> np.ndarray:
        """(N, K) monomials of the pixel position, scaled to -1 .. 1."""
        u = 2 * px[:, 0] / self.cpar.imx - 1
        v = 2 * px[:, 1] / self.cpar.imy - 1
        return np.stack([u**i * v**j for i in range(self.degree + 1) for j in range(self.degree + 1 - i)], axis=1)

    def nominal(self, px: np.ndarray, c: int) -> tuple:
        """Origin, direction and the two perpendicular axes (N, 3) of the model's rays; NaN pixels give NaN."""
        seen = np.isfinite(px[:, 0])
        o = np.full((len(px), 3), np.nan)
        d = np.full((len(px), 3), np.nan)
        if seen.any():
            flat = pixels_to_flat(px[seen], self.cals[c], self.cpar)
            o[seen], d[seen] = ray_tracing_batch(flat, self.cals[c], self.cpar.mm)
        e1 = np.cross(d, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        return o, d, e1, np.cross(d, e1)

    def rays(self, px: np.ndarray, c: int) -> tuple:
        o, d, e1, e2 = self.nominal(px, c)
        k = self.terms(px) @ self.coef[c].T  # (N, 4)
        o = o + k[:, :1] * e1 + k[:, 1:2] * e2
        d = d + (k[:, 2:3] * e1 + k[:, 3:4] * e2) / self.distance
        return o, d / np.linalg.norm(d, axis=1, keepdims=True)

    def triangulate(self, obs: np.ndarray) -> np.ndarray:
        """(N, 3) points closest to the corrected rays of ``obs`` (N, C, 2; NaN: not seen)."""
        a = np.zeros((len(obs), 3, 3))
        b = np.zeros((len(obs), 3))
        used = np.zeros(len(obs), int)
        for c in range(obs.shape[1]):
            o, d = self.rays(obs[:, c], c)
            ok = np.isfinite(d[:, 0])
            p = np.eye(3) - d[ok, :, None] * d[ok, None, :]
            a[ok] += p
            b[ok] += np.einsum("nij,nj->ni", p, o[ok])
            used += ok
        out = np.full((len(obs), 3), np.nan)
        good = used >= 2
        out[good] = np.linalg.solve(a[good], b[good][..., None])[..., 0]
        return out


def _system(field: RayField, obs: np.ndarray, at: np.ndarray) -> tuple:
    """For points ``obs`` (N, C, 2) near ``at`` (N, 3): ``E`` (N, 2C, 3), ``y`` (N, 2C) and ``M`` (N, 2C, P) such that the
    distances of ``X`` from the corrected rays, across them, are ``E X - y - M coef``."""
    n, n_cams = obs.shape[:2]
    k = field.coef.shape[2]
    e = np.zeros((n, 2 * n_cams, 3))
    y = np.zeros((n, 2 * n_cams))
    m = np.zeros((n, 2 * n_cams, 4 * n_cams * k))
    for c in range(n_cams):
        o, d, e1, e2 = field.nominal(obs[:, c], c)
        ok = np.isfinite(d[:, 0]) & np.isfinite(at[:, 0])
        t = np.einsum("ni,ni->n", at[ok] - o[ok], d[ok]) / field.distance
        phi = field.terms(obs[ok, c])
        for axis, ek in enumerate((e1, e2)):
            row = 2 * c + axis
            e[ok, row] = ek[ok]
            y[ok, row] = np.einsum("ni,ni->n", ek[ok], o[ok])
            m[ok, row, 4 * k * c + k * axis : 4 * k * c + k * (axis + 1)] = phi
            m[ok, row, 4 * k * c + k * (2 + axis) : 4 * k * c + k * (3 + axis)] = t[:, None] * phi
    return e, y, m


def fit_ray_field(cals: list, cpar: Any, tracers: np.ndarray, anchors: Anchors | None = None, degree: int = 2,
                  anchor_share: float = 0.2, prior_mm: float = 0.5, sigma_mm: float = 0.05, iterations: int = 2,
                  inlier_mm: float = 1.0) -> RayField:
    """The ray field of ``tracers`` (N, C, 2: matched blobs) and ``anchors``."""
    k = (degree + 1) * (degree + 2) // 2
    field = RayField(cals, cpar, degree, np.zeros((len(cals), 4, k)))
    start = field.triangulate(tracers)
    o, d = field.rays(tracers[:, 0], 0)
    field.distance = float(np.nanmedian(np.einsum("ni,ni->n", start - o, d)))
    size = field.coef.size
    for _ in range(iterations):
        at = field.triangulate(tracers)
        e, y, m = _system(field, tracers, at)
        resid = np.einsum("nri,ni->nr", e, np.nan_to_num(at)) - y - m @ field.coef.ravel()
        keep = np.isfinite(at[:, 0]) & (np.abs(resid).max(axis=1) < max(inlier_mm, 4 * np.nanmedian(np.abs(resid))))
        e, y, m = e[keep], y[keep], m[keep]
        # eliminate every tracer's X: project the rows onto what no point can explain
        gram = np.einsum("nri,nrj->nij", e, e) + 1e-9 * np.eye(3)
        solve = np.linalg.solve(gram, e.transpose(0, 2, 1))  # (n, 3, 2C)
        pm = m - e @ (solve @ m)
        py = y - np.einsum("nri,ni->nr", e, np.einsum("nir,nr->ni", solve, y))
        h = np.einsum("nrp,nrq->pq", pm, pm, optimize=True)
        g = -np.einsum("nrp,nr->p", pm, py, optimize=True)
        weight_tracers = float(keep.sum())
        if anchors is not None:
            ea, ya, ma = _system(field, anchors.obs, anchors.xyz)
            rhs = np.einsum("nri,ni->nr", ea, anchors.xyz) - ya
            w = anchor_share / (1 - anchor_share) * weight_tracers / max(len(anchors), 1)
            h = h + w * np.einsum("nrp,nrq->pq", ma, ma, optimize=True)
            g = g + w * np.einsum("nrp,nr->p", ma, rhs, optimize=True)
        h = h / sigma_mm**2 + np.eye(size) / prior_mm**2
        field.coef = np.linalg.solve(h, g / sigma_mm**2).reshape(field.coef.shape)
    return field


def joint_camera_fit(cals: list, cpar: Any, vpar: Any, tracers: np.ndarray, anchors: Anchors | None, free: tuple,
                     anchor_share: float = 0.2, max_points: int = 1500, loss: str = "soft_l1") -> list:
    """The control for the ray field: the camera parameters ``free`` of all cameras fitted *together* to the same data,
    the tracers triangulated inside the residual (a bundle adjustment) and the anchors held at their known positions."""
    import copy

    from scipy.optimize import least_squares

    from openptv2.vsc.frame import _PARAMS, _project, _triangulate

    tracers = tracers[:max_points]
    base = np.array([float(_PARAMS[n][0](c)) for c in cals for n in free])
    steps = np.array([_PARAMS[n][2] for _ in cals for n in free], float)
    weight = 0.0 if anchors is None else np.sqrt(anchor_share / (1 - anchor_share) * len(tracers) / len(anchors))

    def cameras(x: np.ndarray) -> list:
        out = [copy.deepcopy(c) for c in cals]
        for i, cal in enumerate(out):
            for j, name in enumerate(free):
                _PARAMS[name][1](cal, base[i * len(free) + j] + steps[i * len(free) + j] * x[i * len(free) + j])
            cal.invalidate_mmlut()
        return out

    def residual(x: np.ndarray) -> np.ndarray:
        trial = cameras(x)
        pts = _triangulate(tracers, trial, cpar, vpar)
        parts = [np.nan_to_num(_project(pts, trial, cpar) - tracers).ravel()]
        if anchors is not None:
            parts.append(weight * np.nan_to_num(anchors.obs - _project(anchors.xyz, trial, cpar)).ravel())
        return np.concatenate(parts)

    fit = least_squares(residual, np.zeros(len(base)), loss=loss, diff_step=1.0, x_scale="jac", max_nfev=40)
    return cameras(fit.x)


@dataclass
class Score:
    case: str
    method: str
    disparity_um: float  # RMS distance of the exact rays of a particle from their closest point
    total: float  # RMS 3D error [um]
    shape: float  # ... after the best linear map
    scale: float
    gradient: float  # RMS of the error's gradient (the relative error of velocities) [%]


def score(case: str, method: str, triangulate: Any, rays_of: Any, truth: Any, setup: bench.Setup, n: int = 3000) -> Score:
    """``triangulate``: (N, C, 2) -> (N, 3). Scored on exact observations of random points of the volume."""
    from scipy.spatial import cKDTree

    from openptv2.vsc.velocity import local_gradients

    pts = bench.volume_points(setup, n, seed=123)
    obs = truth.project(pts)
    ok = np.isfinite(obs).all(axis=(1, 2))
    pts, obs = pts[ok], obs[ok]
    found = triangulate(obs)
    split = frame_error(found, pts)
    gaps = []
    for c in range(obs.shape[1]):
        o, d = rays_of(obs[:, c], c)
        rel = found - o
        gaps.append(np.sum((rel - np.einsum("ni,ni->n", rel, d)[:, None] * d) ** 2, axis=1))
    neighbours = cKDTree(pts).query(pts, k=25)[1]
    grad = local_gradients(pts, found - pts, neighbours)
    return Score(case, method, 1e3 * float(np.sqrt(np.nanmean(gaps))), split.total, split.after_affine, split.scale,
                 100 * float(np.sqrt(np.mean(np.sum(grad**2, axis=(1, 2))))))


def block(setup: bench.Setup, truth: Any, z_levels: list, n: int = 120, noise_px: float = 0.35, seed: int = 5) -> Anchors:
    """A synthetic calibration block: ``n`` known points on planes at ``z_levels``, seen by the truth rig."""
    from openptv2.vsc.design import planes

    xyz = planes(setup.box, z_levels, n, seed)
    obs = truth.observe(xyz, noise_px, np.random.default_rng(seed))
    keep = np.isfinite(obs[..., 0]).sum(axis=1) >= 3
    return Anchors(xyz[keep], obs[keep])


def study(setup: bench.Setup, cases: tuple = (("drift", 0.5), ("wedge", 1.0), ("warp", 0.3), ("cylinder", 0.3),
                                              ("cylinder", 0.9), ("index", 0.01)),
          degrees: tuple = (1, 2, 3), z_levels: tuple = (-70, -55, -40, -25), particles: int = 4000,
          controls: bool = True) -> list:
    from openptv2.vsc.correct import correct_with_fixed_points
    from openptv2.vsc.select import CANDIDATES

    cals, cpar, vpar = setup.rig.cals, setup.rig.cpar, setup.vpar
    out = []
    for kind, size in cases:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            if kind == "index":
                case = bench.Case("index", size, setup.rig.with_(n_water=setup.rig.n_water * (1 + size)), list(cals))
                name = f"fluid index +{100 * size:g} %"
            else:
                case = bench.make_case(setup, kind, size)
                name = f"{kind} {size:g} px"
        tracers = case.truth.observe(bench.volume_points(setup, particles, seed=9), setup.noise_px, np.random.default_rng(9))
        tracers = tracers[np.isfinite(tracers).all(axis=(1, 2))]
        anchors = block(setup, case.truth, list(z_levels))

        def add(method: str, tri: Any, rays: Any, name: str = name, truth: Any = case.truth) -> None:
            out.append(score(name, method, tri, rays, truth, setup))

        def of_cameras(method: str, c_list: list, add: Any = add) -> None:
            plain = RayField(c_list, cpar, 0, np.zeros((len(c_list), 4, 1)))
            add(method, plain.triangulate, plain.rays)

        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            of_cameras("no correction", case.model)
            for model, free in CANDIDATES.items():
                new = correct_with_fixed_points(case.model, cpar, vpar, tracers, free=free,
                                                anchors=anchors.per_camera(), anchor_share=0.2).cals
                of_cameras(f"camera model: {model}", new)
            if controls:
                for model, free in CANDIDATES.items():
                    joint = joint_camera_fit(case.model, cpar, vpar, tracers, anchors, free)
                    of_cameras(f"joint fit: {model}", joint)
            for degree in degrees:
                field = fit_ray_field(case.model, cpar, tracers, anchors, degree)
                add(f"ray field, degree {degree}", field.triangulate, field.rays)
    return out


def table(rows: list) -> str:
    out = ["| error of the cameras | correction | rays miss um | 3D error um | shape um | scale - 1 % | gradient of the error % |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r.case} | {r.method} | {r.disparity_um:.1f} | {r.total:.0f} | {r.shape:.0f} | {100 * (r.scale - 1):+.2f} | "
                   f"{r.gradient:.2f} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--box", type=float, nargs=6, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--anchor-z", type=float, nargs="+", default=[-70, -55, -40, -25])
    parser.add_argument("--noise", type=float, default=0.15)
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box), noise_px=args.noise)
    print(table(study(setup, degrees=tuple(args.degrees), z_levels=tuple(args.anchor_z))))


if __name__ == "__main__":
    main()
