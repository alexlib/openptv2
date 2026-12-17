"""Where to put the calibration target: the calibration error in the measurement volume that a layout leaves.

An idea of the Calibration Wizard (Richardson et al. 2013, used by calibmar's pose suggestion): choose the next target pose
that minimises the expected uncertainty of the camera parameters, from the Jacobian of the reprojection error. Here it is
asked of a whole layout and answered where it matters: in the measured volume, in micrometres and in the velocity.

For a target of known points seen by every camera with centroid noise ``sigma`` (px), the parameters ``free`` of each camera
have the covariance ``(J^T J / sigma^2 + prior)^-1`` (``J``: the Jacobian of the pixels of the target points, by finite
differences; a weak prior of ``prior_px`` pixels per parameter keeps the directions the target cannot see finite: they come
out as large uncertainties). A random point of the volume, seen at fixed pixels, is triangulated with cameras that differ
by such parameter errors; the covariance of its position is ``A Sigma A^T`` with ``A`` the finite-difference sensitivity of the
triangulation. The displacement field of the volume that one draw of the parameters gives has a gradient (the change of
every velocity, ``select.velocity_effect``), so the layout's effect on the velocities is the spread of that over draws.

    uv run python -m openptv2.vsc.design --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
from dataclasses import dataclass
from typing import Any

import numpy as np

from openptv2.vsc.frame import _PARAMS, MODELS, _project, _triangulate


@dataclass
class Layout:
    name: str
    rms_um: float  # RMS 3D position error of the volume that the calibration uncertainty causes
    xyz_um: np.ndarray  # (3,) its RMS along each axis
    scale: float  # 1 sigma of the induced velocity change: a uniform scale
    anisotropic: float  # ... the rest of the mean gradient
    varying: float  # ... the part that varies in space
    n_points: int


def _jacobian(cal: Any, cpar: Any, pts: np.ndarray, free: tuple) -> np.ndarray:
    """(2N, p) derivative of the pixels of ``pts`` in camera ``cal`` with respect to the parameters ``free``."""
    cols = []
    for par in free:
        get, put, h, _ = _PARAMS[par]
        base = float(get(cal))
        out = []
        for sign in (1.0, -1.0):
            trial = copy.deepcopy(cal)
            put(trial, base + sign * h)
            trial.invalidate_mmlut()
            out.append(_project(pts, [trial], cpar)[:, 0])
        cols.append(((out[0] - out[1]) / (2 * h)).ravel())
    return np.stack(cols, axis=1)


def parameter_covariance(cal: Any, cpar: Any, target: np.ndarray, free: tuple, sigma_px: float, prior_px: float) -> np.ndarray:
    jac = _jacobian(cal, cpar, target, free)
    scale = np.sqrt(np.mean(jac**2, axis=0))  # pixels per unit of each parameter
    prior = np.diag((scale / prior_px) ** 2)  # a one-sigma prior change moves the target's pixels by prior_px
    return np.asarray(np.linalg.inv(jac.T @ jac / sigma_px**2 + prior))


def evaluate(name: str, cals: list, cpar: Any, vpar: Any, target: np.ndarray, volume: np.ndarray, free: tuple,
             sigma_px: float = 0.35, prior_px: float = 5.0, draws: int = 40, seed: int = 0) -> Layout:
    """The :class:`Layout` of ``target`` (N, 3 known points, every one seen by every camera) for the cameras ``cals``."""
    from scipy.spatial import cKDTree

    from openptv2.vsc.velocity import local_gradients

    rng = np.random.default_rng(seed)
    obs = _project(volume, cals, cpar)
    base = _triangulate(obs, cals, cpar, vpar)
    neighbours = cKDTree(base).query(base, k=25)[1]
    sens, chol = [], []
    for c, cal in enumerate(cals):
        cov = parameter_covariance(cal, cpar, target, free, sigma_px, prior_px)
        chol.append(np.linalg.cholesky(cov))
        cols = []
        for par in free:
            get, put, h, _ = _PARAMS[par]
            moved = []
            for sign in (1.0, -1.0):
                trial = [copy.deepcopy(k) for k in cals]
                put(trial[c], float(get(cal)) + sign * h)
                trial[c].invalidate_mmlut()
                moved.append(_triangulate(obs, trial, cpar, vpar))
            cols.append((moved[0] - moved[1]) / (2 * h))
        sens.append(np.stack(cols, axis=2))  # (M, 3, p)
    var = np.zeros((len(volume), 3))
    for a, ch in zip(sens, chol, strict=True):
        cov = ch @ ch.T
        var += np.einsum("mip,pq,miq->mi", a, cov, a)
    scales, anis, varying = [], [], []
    for _ in range(draws):
        d = sum(a @ (ch @ rng.normal(size=ch.shape[0])) for a, ch in zip(sens, chol, strict=True))  # (M, 3)
        g = local_gradients(base, d, neighbours)
        mean = g.mean(axis=0)
        s = np.trace(mean) / 3
        scales.append(s)
        anis.append(np.linalg.norm(mean - s * np.eye(3)))
        varying.append(np.sqrt(np.mean(np.sum((g - mean) ** 2, axis=(1, 2)))))
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
    return Layout(name, 1e3 * float(np.sqrt(var.sum(axis=1).mean())), 1e3 * np.sqrt(var.mean(axis=0)), rms(scales), rms(anis),
                  rms(varying), len(target))


def planes(box: np.ndarray, z_levels: list, n: int, seed: int = 0) -> np.ndarray:
    """``n`` points spread over planes at ``z_levels`` (same x, y extent as the box)."""
    rng = np.random.default_rng(seed)
    z = np.repeat(np.asarray(z_levels, float), int(np.ceil(n / len(z_levels))))[:n]
    return np.column_stack([rng.uniform(box[0, 0], box[0, 1], n), rng.uniform(box[1, 0], box[1, 1], n), z])


LAYOUTS = {
    "the real block: four planes z -70 .. -25": [-70, -55, -40, -25],
    "four planes across the volume z -20 .. 20": [-20, -7, 7, 20],
    "the block and the volume z -70 .. 20": [-70, -45, -20, 0, 20],
    "two planes at the volume's edges z -20, 20": [-20, 20],
    "two planes far away z -70, -25": [-70, -25],
    "one plane in the middle z 0": [0],
    "one plane far away z -47": [-47],
}


def study(setup: Any, free: tuple, n_points: int = 120, sigma_px: float = 0.35, layouts: dict | None = None) -> list:
    cals, cpar, vpar = setup.rig.cals, setup.rig.cpar, setup.vpar
    box = np.asarray(setup.box, float)
    volume = np.random.default_rng(1).uniform(box[:, 0], box[:, 1], (400, 3))
    keep = np.isfinite(_project(volume, cals, cpar)).all(axis=(1, 2))
    out = []
    for name, levels in (layouts or LAYOUTS).items():
        target = planes(box, levels, n_points)
        target = target[np.isfinite(_project(target, cals, cpar)).all(axis=(1, 2))]
        out.append(evaluate(name, cals, cpar, vpar, target, volume[keep], free, sigma_px))
    return out


def table(rows: list) -> str:
    lines = ["| target layout | points | 3D error from the calibration (rms um; x / y / z) | velocity change, 1 sigma: scale / rest / varying |",
             "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.name} | {r.n_points} | {r.rms_um:.0f} ({r.xyz_um[0]:.0f} / {r.xyz_um[1]:.0f} / {r.xyz_um[2]:.0f}) | "
                     f"{100 * r.scale:.2f} / {100 * r.anisotropic:.2f} / {100 * r.varying:.2f} % |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from openptv2.vsc import benchmark as bench

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--box", type=float, nargs=6, required=True)
    parser.add_argument("--points", type=int, default=120)
    parser.add_argument("--sigma", type=float, default=0.35, help="centroid noise of the target dots [px]")
    parser.add_argument("--focal-length", action="store_true", help="also let the focal length of each camera be unknown")
    args = parser.parse_args(argv)
    free = MODELS["all incl. focal length" if args.focal_length else "exterior + interior + lens (openptv2 selfcal)"]
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box))
    print(f"Calibration uncertainty from the target alone, {len(free)} parameters per camera"
          f"{' (focal length free)' if args.focal_length else ''}, dot noise {args.sigma} px\n")
    print(table(study(setup, free, args.points, args.sigma)))


if __name__ == "__main__":
    main()
