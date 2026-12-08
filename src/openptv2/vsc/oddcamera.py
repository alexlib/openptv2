"""Twist 2: drop the one camera of a four-camera match that does not belong to it
(docs/plans/2026-12-08-calibration-twists.md).

Most wrong four-camera matches of a calibrated rig are a real particle with one wrong blob. The test: with centroid
noise ``sigma``, the squared reprojection residuals of the four-ray point, in units of ``sigma^2``, minus those of the
best three-ray point, is a chi-square with 2 degrees of freedom if the left-out blob belongs to the point. When it is
larger than ``threshold`` (13.8: one right match in a thousand), the camera is left out and the point triangulated
from the other three. Nothing is rejected, so no particle is lost.

    uv run python -m openptv2.vsc.oddcamera --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.storage import RunStore
from openptv2.vsc import benchmark as bench
from openptv2.vsc.dumbbell import triangulate
from openptv2.vsc.frame import _project


def residual_ss(obs_px: np.ndarray, cals: list, cpar: Any, vpar: Any) -> tuple:
    """Positions (M, 3) of ``obs_px`` (M, C, 2; NaN: camera not used) and the sum of squared residuals [px^2]."""
    pos = triangulate(obs_px, cals, cpar, vpar)
    r = obs_px - _project(pos, cals, cpar)
    return pos, np.nansum(r**2, axis=(1, 2))


def noise_estimate(obs_px: np.ndarray, cals: list, cpar: Any, vpar: Any) -> float:
    """Per-axis centroid noise [px] from the median residual of the matches themselves: for four cameras the residual
    sum of squares over ``sigma^2`` is a chi-square with 5 degrees of freedom (median 4.35)."""
    _, ss = residual_ss(obs_px, cals, cpar, vpar)
    return float(np.sqrt(np.nanmedian(ss) / 4.351))


def odd_camera(obs_px: np.ndarray, cals: list, cpar: Any, vpar: Any, sigma_px: float, threshold: float = 13.8) -> tuple:
    """(positions (M, 3), left-out camera (M,), -1 where all four are kept) of four-camera matches ``obs_px``."""
    pos, ss = residual_ss(obs_px, cals, cpar, vpar)
    n_cams = obs_px.shape[1]
    best_ss = np.full(len(obs_px), np.inf)
    best_pos = pos.copy()
    best_cam = np.full(len(obs_px), -1)
    for c in range(n_cams):
        part = obs_px.copy()
        part[:, c] = np.nan
        p, s = residual_ss(part, cals, cpar, vpar)
        better = s < best_ss
        best_ss[better], best_pos[better], best_cam[better] = s[better], p[better], c
    drop = (ss - best_ss) / sigma_px**2 > threshold
    return np.where(drop[:, None], best_pos, pos), np.where(drop, best_cam, -1)


def matches(setup: bench.Setup, case: bench.Case, path: Path, positions: dict, band_px: float) -> tuple:
    """Four-camera matches of openptv2's matcher: (blob pixels (M, 4, 2), particle of every blob (M, 4), truth dict)."""
    setup.vpar.eps0 = band_px * setup.rig.cpar.pix_x
    bench.match(setup, case.model, path, positions)
    store = RunStore(str(path), mode="r")
    obs, pnr, true_pos = [], [], []
    for f in positions:
        _, ids = store.read_correspondences(f)
        ids = np.asarray(ids)[:, :4]
        q = ids[(ids >= 0).all(axis=1)]
        tg = [np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"]) for c in range(4)]
        obs.append(np.stack([tg[c][q[:, c], 1:3] for c in range(4)], axis=1))
        p = np.stack([tg[c][q[:, c], 0].astype(int) for c in range(4)], axis=1)
        pnr.append(p)
        t = np.full((len(p), 3), np.nan)
        for i, row in enumerate(p):
            real = row[row >= 0]
            if len(real):
                vals, count = np.unique(real, return_counts=True)
                if count.max() >= 3:
                    t[i] = positions[f][vals[np.argmax(count)]]
        true_pos.append(t)
    return np.concatenate(obs), np.concatenate(pnr), np.concatenate(true_pos)


def study(setup: bench.Setup, cases: tuple = (("none", 0.0, 1.0), ("drift", 0.25, 1.0), ("drift", 0.5, 2.0), ("warp", 0.25, 1.0)),
          thresholds: tuple = (6.0, 13.8, 30.0)) -> str:
    original = float(setup.vpar.eps0)
    lines = ["| cameras | test | right matches flagged | one-wrong-blob matches flagged (right camera) | 3D error, all: median / 90 % / rms um |",
             "|---|---|---|---|---|"]
    try:
        with tempfile.TemporaryDirectory() as folder:
            for kind, size, band in cases:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    case = (bench.Case("none", 0.0, setup.rig, list(setup.rig.cals)) if kind == "none"
                            else bench.make_case(setup, kind, size))
                    path = Path(folder) / f"{kind}_{size:g}.zarr"
                    positions = bench.record(setup, case.truth, path)
                    obs, pnr, true = matches(setup, case, path, positions, band)
                    sigma = noise_estimate(obs, case.model, setup.rig.cpar, setup.vpar)
                    plain = triangulate(obs, case.model, setup.rig.cpar, setup.vpar)
                right = (pnr >= 0).all(axis=1) & (pnr == pnr[:, :1]).all(axis=1)
                three = np.isfinite(true[:, 0]) & ~right
                odd = np.full(len(pnr), -1)
                for i in np.flatnonzero(three):
                    vals, count = np.unique(pnr[i], return_counts=True)
                    odd[i] = int(np.flatnonzero(pnr[i] != vals[np.argmax(count)])[0])

                def row(name: str, pos: np.ndarray, flagged: np.ndarray | None, cam: np.ndarray | None,
                        label: str = f"{kind} {size:g} px, band {band:g}, noise {sigma:.2f}", true: np.ndarray = true,
                        right: np.ndarray = right, three: np.ndarray = three, odd: np.ndarray = odd) -> str:
                    e = 1e3 * np.linalg.norm(pos - true, axis=1)
                    e = e[np.isfinite(e)]
                    a = b = "-"
                    if flagged is not None and cam is not None:
                        a = f"{100 * flagged[right].mean():.2f} %"
                        b = f"{100 * flagged[three].mean():.0f} % ({100 * (cam[three] == odd[three]).mean():.0f} %)"
                    return f"| {label} | {name} | {a} | {b} | {np.median(e):.0f} / {np.percentile(e, 90):.0f} / {np.sqrt(np.mean(e**2)):.0f} |"

                lines.append(row("all four rays", plain, None, None))
                for threshold in thresholds:
                    with contextlib.redirect_stdout(io.StringIO()):
                        pos, cam = odd_camera(obs, case.model, setup.rig.cpar, setup.vpar, sigma, threshold)
                    lines.append(row(f"odd camera, threshold {threshold:g}", pos, cam >= 0, cam))
    finally:
        setup.vpar.eps0 = original
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--box", type=float, nargs=6, required=True)
    parser.add_argument("--particles", type=int, default=1500)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--noise", type=float, default=0.15)
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box), particles=args.particles, frames=args.frames,
                                       noise_px=args.noise)
    print(study(setup))


if __name__ == "__main__":
    main()
