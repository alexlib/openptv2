"""Twist 5: the epipolar band from the consistency the recording actually has
(docs/plans/archive/2026-12-08-calibration-twists.md).

The matching band ``eps0`` is a hand-set number. Here it is measured: match with a wide band, take for every
four-camera match the distance of one blob from the epipolar line of another (all six pairs), and set the band to
``factor`` times the median of those distances. For Gaussian errors the distance is half-normal, so 4.7 times the
median keeps 99 % of the true matches (six pairs each); the median is hardly moved by ghosts. A calibration that
agrees better then narrows the band, and with it the ghosts, by itself.

    uv run python -m openptv2.vsc.autoband --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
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

from openptv2.algorithms.epi import epi_mm_batch
from openptv2.loco import pixels_to_flat
from openptv2.storage import RunStore
from openptv2.vsc import benchmark as bench

#: band = FACTOR x median epipolar distance. All six camera pairs must pass, so each pair needs the 99.85th percentile
#: of a half-normal (3.17 sigma, median 0.674 sigma) to keep 99 % of the true matches.
FACTOR = 4.7
#: a band wider than this is no setting to use: the cameras disagree, and a band that holds the true matches lets in
#: many ghosts (1 px of camera drift: 6 px band, 30 % ghosts). Correct the cameras instead.
WIDEST_PX = 2.0
#: the 95th percentile of the epipolar distances over their median; 2.9 for normally spread errors (wp2: 3.3). Above
#: this the errors have a long tail (case 352: 9.8, most blobs 0.03 px off, some far more) and FACTOR x median cuts
#: off true matches: there the band from the median was 0.13 px and lost 2 % of the true particles against the
#: ground truth (recall 0.971 at 0.5 px), so no band is offered.
MAX_TAIL = 4.5


def epipolar_distances(quads: np.ndarray, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    """(M, 6) distance [px] of blob ``j`` from the epipolar segment of blob ``i`` for every camera pair of the matches
    ``quads`` (M, C, 2)."""
    flat = [pixels_to_flat(quads[:, c], cals[c], cpar) for c in range(len(cals))]
    out = []
    for i in range(len(cals)):
        for j in range(i + 1, len(cals)):
            x0, y0, x1, y1 = epi_mm_batch(flat[i][:, 0], flat[i][:, 1], cals[i], cals[j], cpar.mm, vpar)
            a = np.c_[x0, y0]
            ab = np.c_[x1, y1] - a
            rel = flat[j] - a
            cross = ab[:, 0] * rel[:, 1] - ab[:, 1] * rel[:, 0]
            out.append(np.abs(cross) / np.linalg.norm(ab, axis=1) / cpar.pix_x)
    return np.stack(out, axis=1)


def stored_quads(store: Any, frames: list, n_cams: int) -> np.ndarray:
    """Blob centres (M, C, 2) of the stored four-camera matches."""
    out = []
    for f in frames:
        _, ids = store.read_correspondences(f)
        ids = np.asarray(ids)[:, :n_cams]
        q = ids[(ids >= 0).all(axis=1)]
        tg = [np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"]) for c in range(n_cams)]
        out.append(np.stack([tg[c][q[:, c], 1:3] for c in range(n_cams)], axis=1))
    return np.concatenate(out) if out else np.zeros((0, n_cams, 2))


def band_from(quads: np.ndarray, cals: list, cpar: Any, vpar: Any, factor: float = FACTOR) -> float:
    return float(factor * np.nanmedian(epipolar_distances(quads, cals, cpar, vpar)))


def matched_points(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, band_px: float) -> tuple:
    """(blob centres (M, C, 2), frame of each) of the matches seen by every camera, matched again from the stored
    detections of ``frames`` with the band ``band_px``. Nothing is written to the store."""
    from openptv2.recorrespond import correspond_frame

    original = float(vpar.eps0)
    out, frame_of = [], []
    try:
        vpar.eps0 = band_px * float(cpar.pix_x)
        for f in frames:
            _, ids = correspond_frame(store, f, cpar, cals, vpar)
            ids = np.asarray(ids)[:, : len(cals)]
            q = ids[(ids >= 0).all(axis=1)]
            out.append(np.stack([np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"])[q[:, c], 1:3]
                                 for c in range(len(cals))], axis=1))
            frame_of.append(np.full(len(q), f))
    finally:
        vpar.eps0 = original
    if not out:
        return np.zeros((0, len(cals), 2)), np.zeros(0, int)
    return np.concatenate(out), np.concatenate(frame_of)


def matched_quads(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, band_px: float) -> np.ndarray:
    """The blobs of :func:`matched_points`."""
    return np.asarray(matched_points(store, frames, cals, cpar, vpar, band_px)[0])


def tail_ratio(store: Any, frames: list, cals: list, cpar: Any, vpar: Any) -> float:
    """95th percentile over median of the epipolar distances of the matches made with the band in use (``vpar.eps0``):
    how far the errors are from a normal spread (2.9). Matches at the band in use carry few ghosts."""
    quads = matched_quads(store, frames, cals, cpar, vpar, float(vpar.eps0) / float(cpar.pix_x))
    if len(quads) < 20:
        return float("nan")
    d = epipolar_distances(quads, cals, cpar, vpar).ravel()
    d = d[np.isfinite(d)]
    return float(np.percentile(d, 95) / max(np.median(d), 1e-12))


def measure_band(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, wide_px: float = 3.0,
                 factor: float = FACTOR) -> float:
    """The band [px] that the recording asks for with the cameras ``cals``. Matched with ``wide_px`` first; wider again
    if the answer comes close to it (the distances would be cut off). Raises ValueError where it does not apply: fewer
    than three cameras (a pair of blobs cannot be told from a chance pair), or no stable answer. An answer above
    ``WIDEST_PX`` is returned but should not be used as a setting."""
    if len(cals) < 3:
        raise ValueError("the band cannot be measured with two cameras: nothing tells a true pair from a chance one")
    for _ in range(3):
        quads = matched_quads(store, frames, cals, cpar, vpar, wide_px)
        if len(quads) < 20:
            wide_px *= 2
            continue
        band = band_from(quads, cals, cpar, vpar, factor)
        if band <= 0.8 * wide_px:
            return band
        wide_px *= 2
    raise ValueError("cannot measure the band: too few four-camera matches, or cameras too far off")


def study(setup: bench.Setup, cases: tuple = (("none", 0.0), ("drift", 0.1), ("drift", 0.25), ("drift", 0.5), ("drift", 1.0),
                                              ("warp", 0.25), ("warp", 0.5)),
          noises: tuple = (0.1, 0.15, 0.3), wide_px: float = 3.0, factor: float = FACTOR) -> str:
    from openptv2.vsc.correct import correct_with_fixed_points

    pitch = float(setup.rig.cpar.pix_x)
    original = float(setup.vpar.eps0)
    cpar, vpar = setup.rig.cpar, setup.vpar
    lines = ["| noise px | cameras | fixed 1 px: recall / ghosts | measured band px: recall / ghosts | after correction, band px: recall / ghosts |",
             "|---|---|---|---|---|"]
    keep_noise = setup.noise_px
    try:
        with tempfile.TemporaryDirectory() as folder:
            for noise in noises:
                setup.noise_px = noise
                for kind, size in cases:
                    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                        warnings.simplefilter("ignore")
                        case = (bench.Case("none", 0.0, setup.rig, list(setup.rig.cals)) if kind == "none"
                                else bench.make_case(setup, kind, size))
                        path = Path(folder) / f"{kind}_{size:g}_{noise:g}.zarr"
                        positions = bench.record(setup, case.truth, path)
                        frames = list(positions)

                        def run(cals: list, band: float, path: Path = path, positions: dict = positions) -> dict:
                            vpar.eps0 = band * pitch
                            return bench.match(setup, cals, path, positions)

                        def measured(cals: list, run: Any = run, path: Path = path, frames: list = frames) -> tuple:
                            run(cals, wide_px)
                            quads = stored_quads(RunStore(str(path), mode="r"), frames, len(cals))
                            band = band_from(quads, cals, cpar, vpar, factor)
                            return band, run(cals, band), quads

                        fixed = run(case.model, 1.0)
                        band, found, quads = measured(case.model)
                        new = correct_with_fixed_points(case.model, cpar, vpar, quads).cals
                        band2, found2, _ = measured(new)
                    cell = lambda m: f"{100 * m['recall']:.1f} % / {100 * m['ghost_share']:.2f} %"  # noqa: E731
                    lines.append(f"| {noise:g} | {kind} {size:g} px | {cell(fixed)} | {band:.2f}: {cell(found)} | "
                                 f"{band2:.2f}: {cell(found2)} |")
    finally:
        vpar.eps0 = original
        setup.noise_px = keep_noise
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--box", type=float, nargs=6, required=True)
    parser.add_argument("--particles", type=int, default=1500)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--factor", type=float, default=FACTOR)
    args = parser.parse_args(argv)
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box), particles=args.particles, frames=args.frames)
    print(study(setup, factor=args.factor))


if __name__ == "__main__":
    main()
