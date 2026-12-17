"""Twist 5: the epipolar band from the consistency the recording actually has
(docs/plans/archive/2026-12-08-calibration-twists.md).

The matching band ``eps0`` is a hand-set number. Here it is measured: match with a wide band, take for every
four-camera match the distance of one blob from the epipolar line of another (all six pairs), and set the band to
``factor`` times the median of those distances. For Gaussian errors the distance is half-normal, so 4.7 times the
median keeps 99 % of the true matches (six pairs each); the median is hardly moved by ghosts. A calibration that
agrees better then narrows the band, and with it the ghosts, by itself.

Dense images (about 0.02 particles per pixel and up): the median *is* moved by ghosts there, because the matcher picks
the wrong candidate that lies closest to the line, and the rule asks for 2-4 px where 0.35-0.5 px is best
(docs/plans/2026-12-08-image-correlation-self-calibration.md, "Setting the band"). :func:`band_from_candidates` needs no
matching: it measures every blob of one camera against the epipolar line of every blob of another. Wrong candidates
spread evenly across the line; true partners pile up in a sharp peak. The band is the peak's offset (the calibration
error left) plus ``SHARP_FACTOR`` times its width (the blob position noise).

    uv run python -m openptv2.vsc.autoband --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import warnings
from dataclasses import dataclass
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
#: band = |offset of the peak| + SHARP_FACTOR x width of its sharp part (:func:`band_from_candidates`). Chosen on the
#: end-to-end truth test (0.01-0.04 particles per pixel, image-corrected cameras), checked on a second random scene.
SHARP_FACTOR = 6.0
#: without a sharp part (one hump: real images so far) nothing true lies beyond the hump: band = |offset| + this
#: factor x its width (99.7 % of a Gaussian). Not checked against a truth; on wp2 it gives 1.1 px (in use: 1.0 px).
SINGLE_FACTOR = 3.0
#: a sharp part is taken as real when two parts fit the histogram better than one by this much chi-square
MIN_GAIN = 25.0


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


def candidate_distances(px_a: np.ndarray, px_b: np.ndarray, cal_a: Any, cal_b: Any, cpar: Any, z_range: tuple,
                        reach: float = 4.0) -> np.ndarray:
    """Signed distance [px] of every blob ``px_a`` (N, 2) of camera ``a`` from the epipolar segment (``z_range``) of
    every blob ``px_b`` (M, 2) of camera ``b``, for the blobs within ``reach`` px of the segment and beside it; no
    matching. The sign is that of ``rectify.epipolar_offsets``."""
    from scipy.spatial import cKDTree

    from openptv2 import rectify
    from openptv2.loco import project_pixels

    px_a = np.asarray(px_a, float)
    px_a = px_a[np.isfinite(px_a).all(axis=1)]
    origin, direction = rectify.rays(np.asarray(px_b, float), cal_b, cpar)
    ends = []
    for z in z_range:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - origin[:, 2]) / direction[:, 2]
        ends.append(project_pixels(origin + t[:, None] * direction, cal_a, cpar))
    start, stop = ends
    length = np.linalg.norm(stop - start, axis=1)
    ok = np.isfinite(length) & (length > 0)
    if not ok.any() or len(px_a) == 0:
        return np.zeros(0)
    start, stop, length = start[ok], stop[ok], length[ok]
    unit = (stop - start) / length[:, None]
    near = cKDTree(px_a).query_ball_point((start + stop) / 2, length / 2 + reach)
    j = np.repeat(np.arange(len(start)), [len(n) for n in near])
    i = np.concatenate([np.asarray(n, int) for n in near]) if len(j) else np.zeros(0, int)
    rel = px_a[i] - start[j]
    along = np.sum(rel * unit[j], axis=1)
    across = rel[:, 1] * unit[j, 0] - rel[:, 0] * unit[j, 1]
    keep = (along >= 0) & (along <= length[j]) & (np.abs(across) < reach)
    return np.asarray(across[keep], float)


@dataclass
class Peak:
    """The pile of true partners in the distances of :func:`candidate_distances`."""

    centre: float  #: [px] the calibration error left for this camera pair
    sharp: float  #: [px] width of the sharp part (single blobs: their position noise)
    broad: float  #: [px] width of the broad part (blobs merged with neighbours)
    contrast: float  #: height of the peak over the floor of wrong candidates
    single: float = float("nan")  #: [px] width of one Gaussian fitted alone
    two_parts: bool = True  #: False: no sharp part (one hump only); ``sharp`` is then ``single``
    gain: float = float("nan")  #: how much better two parts fit than one (drop of chi-square)


def candidate_peak(distances: np.ndarray, reach: float = 4.0, bin_px: float = 0.05) -> Peak:
    """Fit a sharp and a broad Gaussian on one centre over a flat floor to the histogram of ``distances``."""
    from scipy.optimize import curve_fit

    edges = np.arange(-reach, reach + bin_px / 2, bin_px)
    h, _ = np.histogram(distances, edges)
    x = (edges[:-1] + edges[1:]) / 2

    def model(x: np.ndarray, a1: float, m: float, s1: float, a2: float, s2: float, c: float) -> np.ndarray:
        return a1 * np.exp(-((x - m) ** 2) / (2 * s1**2)) + a2 * np.exp(-((x - m) ** 2) / (2 * s2**2)) + c

    def one(x: np.ndarray, a: float, m: float, s: float, c: float) -> np.ndarray:
        return a * np.exp(-((x - m) ** 2) / (2 * s**2)) + c

    floor = float(np.median(h[np.abs(x) > 0.6 * reach]))
    i = int(np.argmax(h))
    top = max(h[i] - floor, 1.0)
    lo, hi = 0.01, 0.15  # the sharp part's limits
    p, _ = curve_fit(model, x, h, p0=[top, x[i], 0.06, 0.2 * top, 0.4, floor],
                     bounds=([0, -reach, lo, 0, hi, 0], [np.inf, reach, hi, np.inf, 2.0, np.inf]), maxfev=20000)
    q, _ = curve_fit(one, x, h, p0=[top, x[i], 0.2, floor], bounds=([0, -reach, 0.01, 0], [np.inf, reach, 2.0, np.inf]),
                     maxfev=20000)
    chi2 = [float(np.sum((h - f) ** 2 / np.maximum(f, 1.0))) for f in (one(x, *q), model(x, *p))]
    gain = chi2[0] - chi2[1]
    two = bool(1.05 * lo < p[2] < 0.95 * hi and gain > MIN_GAIN)
    centre, sharp = (float(p[1]), float(p[2])) if two else (float(q[1]), float(q[2]))
    return Peak(centre, sharp, float(p[4]), float((p[0] + p[3]) / max(p[5], 1e-9)), float(q[2]), two, gain)


def band_from_candidates(blobs: list, cals: list, cpar: Any, z_range: tuple, factor: float = SHARP_FACTOR,
                         reach: float = 4.0, single_factor: float = SINGLE_FACTOR) -> tuple:
    """(band [px], {(a, b): Peak}) from the blobs alone, no matching. ``blobs``: per frame, a list of (N_c, 2) blob
    centres per camera. Band = the largest peak offset of the camera pairs + ``factor`` x the median sharp width of
    the pairs whose peak has a sharp part. Where none has (real images so far: one hump only), ``single_factor`` x the
    median width of one Gaussian instead."""
    peaks = {}
    for a in range(len(cals)):
        for b in range(a + 1, len(cals)):
            d = np.concatenate([candidate_distances(fr[a], fr[b], cals[a], cals[b], cpar, z_range, reach)
                                for fr in blobs])
            peaks[(a, b)] = candidate_peak(d, reach)
    sharp = [p.sharp for p in peaks.values() if p.two_parts]
    width = factor * float(np.median(sharp)) if sharp else single_factor * float(np.median([p.single for p in peaks.values()]))
    band = max(abs(p.centre) for p in peaks.values()) + width
    return float(band), peaks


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
