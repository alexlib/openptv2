"""Choose the camera model of the correction from the recording itself (step 5 of
docs/plans/2026-12-06-vsc-plan-small-changes.md).

More free camera parameters fit more of the inconsistency, and overfit when there is too little data
(lv_multi, 12 frames: the lens terms lost matches that the principal point alone kept). Which model
is right depends on the recording, so it is decided by cross-validation over frames: the cameras are
fitted to the points of all but one block of frames (``vsc.correct``, points held fixed), and the
frames of the block that was left out are matched again from their detections with these cameras.

The score is what the correction is for: the number of *consistent* four-camera matches (all cameras'
blobs within 1 px of the match's own reprojection) at several bands, against the starting cameras,
averaged as a log ratio over the bands. A narrow band shows whether the cameras agree more, a wide one
whether the model lost particles somewhere it was not fitted (it cannot be seen in the residuals of
points the starting calibration already matched: the first version of this module, scoring those,
chose the lens terms for lv_multi where they lose 14 % of the matches). The leave-one-camera-out
residual of the held-out points is reported alongside.

Matches are not the whole goal: the lens terms win on matches and can bias strain and vorticity (the
velocity study, docs/plans/2026-12-06-vsc-plan-small-changes.md). A model is therefore refused when the
correction it makes would change the velocities by more than ``max_velocity_change`` (default 1 %,
:func:`velocity_effect`: the gradient of the displacement the correction gives the points, which is the
change it induces in every velocity, a uniform scale or stretch, and a part that differs from place to
place and so changes strain and vorticity). The default was 0.5 % until 2026-12-08, when the user took 1 %
(without a ground truth a tighter guard refuses models for a risk that cannot be confirmed; 1 % is below the
per-particle noise). On the truth benchmark, a change of 0.5 % or more went with a
worse velocity error in 3 of 4 cases, a smaller one never did. The tolerance is a policy: raise it to
take the matches, ``None`` switches the test off.

With a calibration block as ``anchors`` (``vsc.anchors``) the block's points join the fits (a fold of them is
left out each time) and give a third, independent test: a model that leaves the *left-out* block points
further from their known positions than the starting cameras (by more than ``max_block_worsening``,
default 5 %) is refused, whatever it does to the matches.

The model chosen, among those allowed, is the simplest whose score is within one standard error of the
best (paired over the folds), and "as calibrated" unless the best gains at least ``min_gain``.

    uv run python -m openptv2.vsc.select <parameters.yaml> [--frames 40] [--folds 4]
"""

from __future__ import annotations

import argparse
import copy
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.vsc.frame import MODELS

NONE = "as calibrated"
ANCHOR_SHARE = 0.2  # the block carries 20 % of each camera's weight in a fit (wp2, lv_multi: tracers +59 %, held-out block -23..-28 %)
MAX_BLOCK_WORSENING = 0.05  # the held-out block may get at most 5 % worse than with the starting cameras
MAX_VELOCITY_CHANGE = 0.01  # a correction may change velocities by at most 1 % (see ``velocity_effect``)
BANDS_PX = (0.5, 1.0, 2.0)
# simplest first; the number of free parameters orders them
CANDIDATES = {
    "exterior": MODELS["exterior"],
    "exterior + principal point": MODELS["exterior + principal point"],
    "exterior + interior + lens": MODELS["exterior + interior + lens (openptv2 selfcal)"],
}


@dataclass
class VelocityEffect:
    """What a correction does to every velocity measured afterwards, from the displacement it gives the points.

    A correction moves the point at ``x`` by ``D(x)``; a velocity ``v`` becomes ``(I + grad D) v``. So the
    gradient of ``D`` is the change the correction induces in the velocities and, through their variation in
    space, in the strain and the vorticity. It is computed from the same blobs triangulated with the old and
    with the new cameras: no truth and no noise (the noise cancels). All in fractions of the velocity."""

    scale: float  # mean of trace(grad D) / 3: every velocity scaled by this fraction
    anisotropic: float  # the rest of the mean gradient: stretch, shear, rotation (Frobenius norm)
    varying: float  # RMS spread of the local gradient about its mean: a change that differs from place to place

    @property
    def size(self) -> float:
        return max(abs(self.scale), self.anisotropic, self.varying)


def velocity_effect(blobs: np.ndarray, old: list, new: list, cpar: Any, vpar: Any, k: int = 24,
                    max_points: int = 3000) -> VelocityEffect:
    """The :class:`VelocityEffect` of replacing the cameras ``old`` by ``new`` on the (N, C, 2) ``blobs``."""
    from scipy.spatial import cKDTree

    from openptv2.vsc.frame import _triangulate
    from openptv2.vsc.velocity import local_gradients

    if len(blobs) > max_points:
        blobs = blobs[np.random.default_rng(0).permutation(len(blobs))[:max_points]]
    x_old, x_new = _triangulate(blobs, old, cpar, vpar), _triangulate(blobs, new, cpar, vpar)
    ok = np.isfinite(x_old).all(axis=1) & np.isfinite(x_new).all(axis=1)
    x_old, x_new = x_old[ok], x_new[ok]
    if len(x_old) < 8:
        raise ValueError("need at least 8 points to measure the change of the velocities")
    k = min(k, len(x_old) - 1)
    neighbours = cKDTree(x_old).query(x_old, k=k + 1)[1]
    grad = local_gradients(x_old, x_new - x_old, neighbours)  # (N, 3, 3): d D_i / d x_j
    mean = grad.mean(axis=0)
    scale = float(np.trace(mean) / 3)
    return VelocityEffect(scale, float(np.linalg.norm(mean - scale * np.eye(3))),
                          float(np.sqrt(np.mean(np.sum((grad - mean) ** 2, axis=(1, 2))))))


@dataclass
class Choice:
    name: str
    scores: dict[str, np.ndarray]  # model -> score of each held-out fold (mean log ratio of consistent matches)
    residual: dict[str, np.ndarray]  # model -> robust leave-one-camera-out residual of each fold [px]
    matches: dict[str, np.ndarray]  # model -> consistent matches at each band, summed over the folds
    n_points: int
    n_frames: int
    folds: int
    reason: str = ""
    free: dict[str, int] = field(default_factory=dict)
    bands: tuple = BANDS_PX
    effect: dict[str, VelocityEffect] = field(default_factory=dict)  # model -> change of the velocities it induces
    max_change: float | None = None  # the tolerance used
    block: dict[str, np.ndarray] = field(default_factory=dict)  # model -> held-out block 3D error of each fold [um]
    block_residual: dict[str, np.ndarray] = field(default_factory=dict)  # ... and the median reprojection error [px]
    max_worsening: float | None = None  # how much worse than the starting cameras the held-out block may get

    def too_big(self, name: str) -> bool:
        """The correction would change the velocities by more than the tolerance."""
        return self.max_change is not None and name in self.effect and self.effect[name].size > self.max_change

    def block_mean(self, name: str) -> float:
        v = self.block.get(name)
        return float(np.nanmean(v)) if v is not None and np.isfinite(v).any() else float("nan")

    def blocked(self, name: str) -> bool:
        """The correction leaves the held-out block points further from their known positions than the start."""
        if self.max_worsening is None or name == NONE or not np.isfinite(self.block_mean(NONE)):
            return False
        return bool(self.block_mean(name) > self.block_mean(NONE) * (1 + self.max_worsening))

    def refused(self, name: str) -> bool:
        return self.too_big(name) or self.blocked(name)

    def text(self) -> str:
        head = " | ".join(f"matches at {b:g} px" for b in self.bands)
        with_block = bool(self.block)
        extra = " held-out block 3D error um |" if with_block else ""
        rows = [f"{self.n_points} points of {self.n_frames} frames, {self.folds} folds of frames.", "",
                f"| model | free parameters | {head} | score | held-out residual px | velocity change: scale / rest / varying % |{extra}",
                "|---|---|" + "---|" * len(self.bands) + "---|---|---|" + ("---|" if with_block else "")]
        base = self.matches[NONE]
        for name in self.scores:
            cells = " | ".join(f"{int(m)} ({100 * (m / b - 1):+.0f} %)" if name != NONE else f"{int(m)}"
                               for m, b in zip(self.matches[name], base))
            se = float(np.std(self.scores[name], ddof=1) / np.sqrt(self.folds)) if self.folds > 1 else float("nan")
            mark = " **chosen**" if name == self.name else (" (refused)" if self.refused(name) else "")
            ef = self.effect.get(name)
            change = f"{100 * ef.scale:+.2f} / {100 * ef.anisotropic:.2f} / {100 * ef.varying:.2f}" if ef else "-"
            tail = ""
            if with_block:
                b0, b = self.block_mean(NONE), self.block_mean(name)
                tail = f" {b:.0f} ({100 * (b / b0 - 1):+.0f} %) |" if name != NONE and np.isfinite(b) else f" {b:.0f} |"
            rows.append(f"| {name}{mark} | {self.free.get(name, 0)} | {cells} | "
                        f"{100 * np.mean(self.scores[name]):+.1f} ± {100 * se:.1f} % | {np.mean(self.residual[name]):.4f} | {change} |{tail}")
        return "\n".join(rows + ["", self.reason])


def robust_rms(vectors: np.ndarray, cap: float) -> float:
    """sqrt(mean(min(|r|, cap)^2)) of (N, C, 2) leave-one-camera-out vectors; NaN entries are ignored."""
    r = np.linalg.norm(vectors, axis=2)
    r = r[np.isfinite(r)]
    return float(np.sqrt(np.mean(np.minimum(r, cap) ** 2)))


def consistent_matches(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, bands_px: tuple,
                       tolerance_px: float = 1.0) -> np.ndarray:
    """Four-camera matches of ``frames`` (matched again from the stored detections with ``cals``) whose
    blobs all lie within ``tolerance_px`` of the match's reprojection, at each band."""
    from openptv2.loco import project_pixels
    from openptv2.recorrespond import correspond_frame

    original = float(vpar.eps0)
    counts = np.zeros(len(bands_px))
    try:
        for i, band in enumerate(bands_px):
            vpar.eps0 = band * float(cpar.pix_x)
            for f in frames:
                pos, ids = correspond_frame(store, f, cpar, cals, vpar)
                ids = np.asarray(ids)
                full = (ids >= 0).all(axis=1)
                if not full.any():
                    continue
                targets = [np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"]) for c in range(len(cals))]
                worst = np.max([np.linalg.norm(targets[c][ids[full, c], 1:3] - project_pixels(pos[full], cals[c], cpar), axis=1)
                                for c in range(len(cals))], axis=0)
                counts[i] += int((worst <= tolerance_px).sum())
    finally:
        vpar.eps0 = original
    return counts


def choose_model(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, models: dict | None = None,
                 folds: int = 4, cap_px: float = 1.0, min_gain: float = 0.02, max_points: int = 6000,
                 match_frames: int = 2, bands_px: tuple = BANDS_PX,
                 max_velocity_change: float | None = MAX_VELOCITY_CHANGE, anchors: Any = None,
                 anchor_share: float = ANCHOR_SHARE, max_block_worsening: float | None = MAX_BLOCK_WORSENING) -> Choice:
    """Cross-validate the camera models over the frames of ``store``; see the module text.
    ``match_frames``: frames of each held-out block that are matched again (the matching is the slow part).
    ``anchors``: a :class:`vsc.anchors.Anchors` (the calibration block), fitted with the particles and held out
    by point in the same folds."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.anchors import block_scores
    from openptv2.vsc.correct import correct_with_fixed_points
    from openptv2.vsc.motion import loco_vectors

    models = models or CANDIDATES
    clean = collect_clean_points(store, frames, len(cals))
    keep, _ = inlier_mask(clean["centre"], clean["pos"], cals, cpar)
    centre, frame_of = clean["centre"][keep], clean["frame"][keep]
    used = sorted(set(frame_of.tolist()))
    if len(used) < 2:
        raise ValueError("need points of at least two frames to hold some out")
    folds = min(folds, len(used))
    fold_of = np.array([used.index(f) % folds for f in frame_of])
    names = [NONE, *models]
    counts = {n: np.zeros((folds, len(bands_px))) for n in names}
    residual = {n: np.zeros(folds) for n in names}
    effects = {n: np.zeros((folds, 3)) for n in models}
    block = {n: np.full(folds, np.nan) for n in names} if anchors is not None else {}
    block_px = {n: np.full(folds, np.nan) for n in names} if anchors is not None else {}
    anchor_fold: np.ndarray = anchors.folds(folds) if anchors is not None else np.zeros(0, int)
    for k in range(folds):
        train, test = centre[fold_of != k], centre[fold_of == k]
        fit_anchors = anchors.per_camera(anchor_fold != k) if anchors is not None else None
        held = [f for i, f in enumerate(used) if i % folds == k][:match_frames]
        fitted = {NONE: cals}
        for name, free in models.items():
            fitted[name] = correct_with_fixed_points(cals, cpar, vpar, train, free=free, max_points=max_points,
                                                     anchors=fit_anchors, anchor_share=anchor_share).cals
        for name in names:
            if anchors is not None:
                score = block_scores(anchors, anchor_fold == k, fitted[name], cpar, vpar)
                block[name][k], block_px[name][k] = score.error_um, score.residual_px
            residual[name][k] = robust_rms(loco_vectors(test, fitted[name], cpar, vpar), cap_px)
            counts[name][k] = consistent_matches(store, held, fitted[name], cpar, vpar, bands_px)
            if name != NONE:
                e = velocity_effect(test, cals, fitted[name], cpar, vpar)
                effects[name][k] = (e.scale, e.anisotropic, e.varying)
    scores = {n: np.mean(np.log((counts[n] + 1.0) / (counts[NONE] + 1.0)), axis=1) for n in names}
    free_counts = {name: len(free) for name, free in models.items()}
    effect = {n: VelocityEffect(*effects[n].mean(axis=0)) for n in models}
    common: dict[str, Any] = dict(residual=residual, matches={n: counts[n].sum(axis=0) for n in names}, n_points=len(centre),
                                  n_frames=len(used), folds=folds, free=free_counts, bands=bands_px, effect=effect,
                                  max_change=max_velocity_change, block=block, block_residual=block_px,
                                  max_worsening=max_block_worsening)
    probe = Choice(NONE, scores, **common)
    allowed = [n for n in models if not probe.refused(n)]
    note = ""
    too_big = [n for n in models if probe.too_big(n)]
    if too_big:
        note += " Refused for changing the velocities by more than {:.1f} %: {}.".format(
            100 * (max_velocity_change or 0), ", ".join(f"{n} ({100 * effect[n].size:.2f} %)" for n in too_big))
    blocked = [n for n in models if probe.blocked(n)]
    if blocked:
        note += " Refused for leaving the held-out block points further from their known positions than the start ({:.0f} um): {}.".format(
            probe.block_mean(NONE), ", ".join(f"{n} ({probe.block_mean(n):.0f} um)" for n in blocked))
    if not allowed:
        return Choice(NONE, scores, reason="No model is allowed." + note, **common)
    best = max(allowed, key=lambda n: scores[n].mean())
    gain = float(np.exp(scores[best].mean()) - 1.0)
    if gain < min_gain:
        return Choice(NONE, scores, reason=f"The best allowed model ({best}) gains {100 * gain:.1f} % < "
                                           f"{100 * min_gain:.0f} %: no correction." + note, **common)
    chosen = best
    for name in sorted(allowed, key=lambda n: free_counts[n]):  # simplest first
        diff = scores[best] - scores[name]
        se = float(np.std(diff, ddof=1) / np.sqrt(folds)) if folds > 1 else 0.0
        if diff.mean() <= se:
            chosen = name
            break
    return Choice(chosen, scores, reason=f"Best allowed: {best} ({100 * gain:.1f} % more consistent matches than as calibrated); "
                                         f"the simplest model within one standard error of it is {chosen}." + note, **common)


def corrected(choice: Choice, store: Any, frames: list, cals: list, cpar: Any, vpar: Any,
              models: dict | None = None, max_points: int = 6000, anchors: Any = None,
              anchor_share: float = ANCHOR_SHARE) -> list:
    """The cameras fitted to all the points (and all the ``anchors``) with the chosen model (a copy of ``cals`` if
    none was chosen)."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.correct import correct_with_fixed_points

    if choice.name == NONE:
        return [copy.deepcopy(c) for c in cals]
    clean = collect_clean_points(store, frames, len(cals))
    keep, _ = inlier_mask(clean["centre"], clean["pos"], cals, cpar)
    free = (models or CANDIDATES)[choice.name]
    return correct_with_fixed_points(cals, cpar, vpar, clean["centre"][keep], free=free, max_points=max_points,
                                     anchors=anchors.per_camera() if anchors is not None else None,
                                     anchor_share=anchor_share).cals


def main(argv: list[str] | None = None) -> None:
    from openptv2.recorrespond import stored_frames
    from openptv2.vsc.heldout import load, split_frames

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--frames", type=int, default=40, help="frames to use, spread over the recording")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--max-velocity-change", type=float, default=MAX_VELOCITY_CHANGE,
                        help="refuse a model whose correction changes velocities by more than this fraction (default 0.01; "
                             "a negative value switches the test off)")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    s = load(args.yaml_file)
    frames = stored_frames(s.store, len(s.cals))
    use, _ = split_frames(frames, args.frames, 1)
    tolerance = None if args.max_velocity_change < 0 else args.max_velocity_change
    choice = choose_model(s.store, use, s.cals, s.cpar, s.vpar, folds=args.folds, max_velocity_change=tolerance)
    print(choice.text())
    if args.out:
        Path(args.out).write_text(choice.text() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
