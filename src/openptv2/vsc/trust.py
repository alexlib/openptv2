"""How well determined is the correction? A bootstrap over frames.

The correction is fitted again to random halves of the frames (and of the calibration block's points); every fit
moves the tracer points by a displacement. If those displacements scatter by about as much as they are large, the
tracers do not determine the correction and it should not be trusted, whatever the ghosts do (a correction fitted
on all matches, ghosts included, and one fitted on the real matches only came out the same on the truth benchmark).

For subsamples of a fraction ``f`` of the frames, drawn without replacement, the scatter of the fits about their mean
is the standard error of the fit to all the frames multiplied by ``sqrt((1 - f) / f)``: for ``f = 0.5`` they are equal.
:func:`bootstrap_correction` divides by that factor, so ``spread_um`` is the standard error of the correction made
with all the frames, and ``size_um / spread_um`` is how many standard errors the correction is.

The same is done for the change of the velocities that the correction induces (``select.velocity_effect``): a mean
and a standard error for its scale, its anisotropic part and its part that varies in space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from openptv2.vsc.correct import ANCHOR_SHARE


@dataclass
class Trust:
    n: int  # fits
    size_um: float  # RMS displacement of the tracer points by the mean of the fits
    spread_um: float  # standard error of that displacement (the fit to all the frames)
    velocity: np.ndarray  # (3,) mean of the induced velocity change: scale, anisotropic, varying [fraction]
    velocity_se: np.ndarray  # (3,) its standard error

    @property
    def sigmas(self) -> float:
        return self.size_um / max(self.spread_um, 1e-12)

    def text(self) -> str:
        names = ("scale", "rest of the mean gradient", "varying in space")
        lines = [f"{self.n} fits to random halves of the frames and of the block points.",
                 f"The correction moves the tracer points by {self.size_um:.0f} um; its standard error is {self.spread_um:.0f} um, "
                 f"so it is {self.sigmas:.1f} standard errors ({'well determined' if self.sigmas >= 3 else 'weakly determined' if self.sigmas >= 1.5 else 'NOT determined by the tracers'}).",
                 "Change of the velocities it induces: " + ", ".join(
                     f"{n} {100 * m:+.2f} +- {100 * e:.2f} %" for n, m, e in zip(names, self.velocity, self.velocity_se, strict=True)) + "."]
        return "\n".join(lines)


def bootstrap_correction(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, free: tuple, blobs: np.ndarray, *,
                         anchors: Any = None, anchor_share: float = ANCHOR_SHARE, n: int = 12, fraction: float = 0.5,
                         max_points: int = 6000, seed: int = 0, points: tuple | None = None) -> Trust:
    """Fit ``free`` to random fractions of ``frames`` (and of the ``anchors``) ``n`` times and see how the displacement
    of ``blobs`` (N, C, 2: pixel blobs of frames the fits did not use) varies."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.correct import correct
    from openptv2.vsc.frame import _triangulate
    from openptv2.vsc.select import velocity_effect

    if len(blobs) < 8:
        raise ValueError(f"only {len(blobs)} blobs of the check frames agree with the starting cameras, too few to measure the "
                         "effect of the correction on")

    if points is None:
        clean = collect_clean_points(store, frames, len(cals))
        keep, _ = inlier_mask(clean["centre"], clean["pos"], cals, cpar)
        points = clean["centre"][keep], clean["frame"][keep]
    centre, frame_of = points
    used = np.array(sorted(set(frame_of.tolist())))
    if len(used) < 4:
        raise ValueError("need points of at least four frames for a bootstrap")
    rng = np.random.default_rng(seed)
    start = _triangulate(blobs, cals, cpar, vpar)
    shifts, effects = [], []
    for _ in range(n):
        chosen = rng.choice(used, size=max(int(fraction * len(used)), 2), replace=False)
        sub = anchors_subset = None
        if anchors is not None:
            take = rng.permutation(len(anchors))[: max(int(fraction * len(anchors)), 3)]
            mask = np.zeros(len(anchors), bool)
            mask[take] = True
            anchors_subset = anchors.per_camera(mask)
        sub = centre[np.isin(frame_of, chosen)]
        new = correct(cals, cpar, vpar, sub, free=free, max_points=max_points, anchors=anchors_subset,
                      anchor_share=anchor_share).cals
        shifts.append(_triangulate(blobs, new, cpar, vpar) - start)
        e = velocity_effect(blobs, cals, new, cpar, vpar)
        effects.append((e.scale, e.anisotropic, e.varying))
    shifts_a = np.array(shifts)  # (n, M, 3)
    ok = np.isfinite(shifts_a).all(axis=(0, 2))
    shifts_a = shifts_a[:, ok]
    mean = shifts_a.mean(axis=0)
    factor = float(np.sqrt((1 - fraction) / fraction))  # subsample scatter / standard error of the full fit
    size = 1e3 * float(np.sqrt(np.mean(np.sum(mean**2, axis=1))))
    spread = 1e3 * float(np.sqrt(np.mean(np.sum((shifts_a - mean) ** 2, axis=2)) * n / (n - 1))) / factor
    eff = np.array(effects)
    return Trust(n, size, spread, eff.mean(axis=0), eff.std(axis=0, ddof=1) / factor)
