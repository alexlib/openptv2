"""Twist 3: fit a trajectory to the image points of all cameras, not to the triangulated points
(docs/plans/archive/2026-12-08-calibration-twists.md).

A particle's path over a window of frames is a polynomial in time. The usual way triangulates every frame and fits
the polynomial to the 3D points, each counted equally. Fitting it to the blob centres instead weights every frame by
what its cameras actually constrain (three or two cameras, even one), and allows a wrong blob to be down-weighted
against the whole track (Huber). With the same four cameras in every frame and no wrong blobs the two are the same
estimate, so any gain comes from those two.

Scored on truth trajectories in a smooth flow: error of position, velocity and acceleration at the window's centre,
across (x, y) and along (z) the viewing axis.

    uv run python -m openptv2.vsc.trajfit --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import io
from typing import Any

import numpy as np

from openptv2.vsc import benchmark as bench
from openptv2.vsc.dumbbell import triangulate
from openptv2.vsc.frame import _project


def truth_trajectories(setup: bench.Setup, n: int, length: int, seed: int = 11, substeps: int = 10) -> tuple:
    """``n`` paths of ``length`` frames (odd) in the flow of ``setup``: positions (n, length, 3) and the velocity
    [mm/frame] and acceleration [mm/frame^2] at the middle frame."""
    rng = np.random.default_rng(seed)
    move = bench.flow(setup, seed)
    margin = np.ptp(setup.box, axis=1) * 0.1
    p = rng.uniform(setup.box[:, 0] + margin, setup.box[:, 1] - margin, (n, 3))
    path = [p]
    for _ in range(length - 1):
        for _ in range(substeps):
            h = 1.0 / substeps
            mid = p + 0.5 * h * move(p)
            p = p + h * move(mid)
        path.append(p)
    path_a = np.stack(path, axis=1)
    centre = path_a[:, length // 2]
    v = move(centre)
    eps = 1e-3
    a = (move(centre + eps * v) - move(centre - eps * v)) / (2 * eps)
    return path_a, v, a


def _basis(length: int, order: int) -> np.ndarray:
    t = np.arange(length) - length // 2
    return np.stack([t**k for k in range(order + 1)], axis=1).astype(float)  # (L, K)


def fit_points(points: np.ndarray, use: np.ndarray, order: int) -> np.ndarray:
    """Polynomial coefficients (n, K, 3) of an unweighted fit to the 3D points (n, L, 3) of the frames ``use``."""
    phi = _basis(points.shape[1], order)
    h = np.einsum("nt,tk,tl->nkl", use.astype(float), phi, phi)
    g = np.einsum("nt,tk,nti->nki", use.astype(float), phi, np.nan_to_num(points))
    ok = use.sum(axis=1) > order
    out = np.full((len(points), order + 1, 3), np.nan)
    out[ok] = np.linalg.solve(h[ok], g[ok])
    return out


def fit_images(obs: np.ndarray, start: np.ndarray, cals: list, cpar: Any, sigma_px: float, huber: float = 0.0,
               iterations: int = 1) -> np.ndarray:
    """Coefficients (n, K, 3) fitted to the blob centres ``obs`` (n, L, C, 2; NaN: not seen) by Gauss-Newton from
    ``start``. ``huber``: residuals beyond ``huber * sigma_px`` count linearly (0: plain least squares)."""
    n, length, n_cams, _ = obs.shape
    order = start.shape[1] - 1
    phi = _basis(length, order)
    coef = start.copy()
    ok = np.isfinite(start).all(axis=(1, 2))
    for _ in range(iterations):
        pts = np.einsum("tk,nki->nti", phi, coef[ok]).reshape(-1, 3)
        pred = _project(pts, cals, cpar)
        jac = np.stack([(_project(pts + step, cals, cpar) - pred) / 0.01 for step in np.eye(3) * 0.01], axis=3)  # (M, C, 2, 3)
        m = int(ok.sum())
        r = obs[ok] - pred.reshape(m, length, n_cams, 2)
        jac = jac.reshape(m, length, n_cams, 2, 3)
        seen = np.isfinite(r[..., 0])
        r = np.nan_to_num(r)
        w = seen.astype(float)
        if huber > 0:
            size = np.linalg.norm(r, axis=3) / (huber * sigma_px)
            w = w / np.maximum(size, 1.0)
        info = np.einsum("ntc,ntcdi,ntcdj->ntij", w, jac, jac)
        grad = np.einsum("ntc,ntcdi,ntcd->nti", w, jac, r)
        h = np.einsum("ntij,tk,tl->nkilj", info, phi, phi).reshape(m, 3 * (order + 1), 3 * (order + 1))
        g = np.einsum("nti,tk->nki", grad, phi).reshape(m, 3 * (order + 1))
        h += 1e-9 * np.eye(h.shape[1])
        coef[ok] += np.linalg.solve(h, g[..., None])[..., 0].reshape(m, order + 1, 3)
    return coef


def observe(setup: bench.Setup, truth: Any, path: np.ndarray, detect_prob: float, wrong: float, seed: int = 1) -> np.ndarray:
    """Blob centres (n, L, C, 2) of ``path``: centroid noise, missed detections, and a share ``wrong`` of the blobs
    replaced by one up to 1.5 px away (another particle's blob inside the matching band)."""
    rng = np.random.default_rng(seed)
    n, length, _ = path.shape
    px = truth.observe(path.reshape(-1, 3), setup.noise_px, rng)
    off = rng.random(px.shape[:2]) < wrong
    radius = 1.5 * np.sqrt(rng.random(px.shape[:2]))
    angle = rng.uniform(0, 2 * np.pi, px.shape[:2])
    px[off] += np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=2)[off]
    px[rng.random(px.shape[:2]) > detect_prob] = np.nan
    return np.asarray(px.reshape(n, length, px.shape[1], 2))


def errors(coef: np.ndarray, path: np.ndarray, v: np.ndarray, a: np.ndarray) -> list:
    """RMS error of position, velocity and acceleration at the middle frame, (lateral, depth) each, in um."""
    centre = path[:, path.shape[1] // 2]
    out = []
    for found, true in ((coef[:, 0], centre), (coef[:, 1], v), (2 * coef[:, 2], a)):
        d = 1e3 * (found - true)
        d = d[np.isfinite(d).all(axis=1)]
        out.append((float(np.sqrt(np.mean(d[:, :2] ** 2))), float(np.sqrt(np.mean(d[:, 2] ** 2)))))
    return out


def study(setup: bench.Setup, n: int = 3000, length: int = 9, order: int = 3,
          scenarios: tuple = (("all seen", 1.0, 0.0), ("12 % missed", 0.88, 0.0), ("30 % missed", 0.7, 0.0),
                              ("12 % missed, 2 % wrong", 0.88, 0.02), ("12 % missed, 10 % wrong", 0.88, 0.10))) -> list:
    cals, cpar, vpar = setup.rig.cals, setup.rig.cpar, setup.vpar
    path, v, a = truth_trajectories(setup, n, length)
    rows = []
    for name, detect, wrong in scenarios:
        obs = observe(setup, setup.rig, path, detect, wrong)
        count = np.isfinite(obs[..., 0]).sum(axis=2)
        with contextlib.redirect_stdout(io.StringIO()):
            pts = triangulate(obs.reshape(-1, obs.shape[2], 2), cals, cpar, vpar).reshape(path.shape)
        usable = (count >= 2) & np.isfinite(pts).all(axis=2)
        plain = fit_points(pts, usable, order)
        quads = fit_points(pts, usable & (count == obs.shape[2]), order)
        rows.append((name, "3D points, four-camera frames only", errors(quads, path, v, a), int(np.isfinite(quads[:, 0, 0]).sum())))
        rows.append((name, "3D points, 2+ cameras", errors(plain, path, v, a), int(np.isfinite(plain[:, 0, 0]).sum())))
        image = fit_images(obs, plain, cals, cpar, setup.noise_px)
        rows.append((name, "image points", errors(image, path, v, a), int(np.isfinite(image[:, 0, 0]).sum())))
        robust = fit_images(obs, plain, cals, cpar, setup.noise_px, huber=2.0, iterations=4)
        rows.append((name, "image points, robust", errors(robust, path, v, a), int(np.isfinite(robust[:, 0, 0]).sum())))
    return rows


def table(rows: list) -> str:
    out = ["| blobs | fit | tracks | position um: across / depth | velocity um/frame | acceleration um/frame^2 |",
           "|---|---|---|---|---|---|"]
    for name, method, e, n in rows:
        out.append(f"| {name} | {method} | {n} | " + " | ".join(f"{lat:.1f} / {dep:.1f}" for lat, dep in e) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--box", type=float, nargs=6, required=True)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--step", type=float, default=0.5, help="RMS step per frame [mm]")
    parser.add_argument("--tracks", type=int, default=3000)
    parser.add_argument("--length", type=int, default=9)
    parser.add_argument("--order", type=int, default=3)
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box), noise_px=args.noise, step_mm=args.step)
    print(table(study(setup, args.tracks, args.length, args.order)))


if __name__ == "__main__":
    main()
