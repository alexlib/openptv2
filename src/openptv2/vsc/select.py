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

The model chosen is the simplest whose score is within one standard error of the best (paired over
the folds), and "as calibrated" unless the best gains at least ``min_gain``.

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
BANDS_PX = (0.5, 1.0, 2.0)
# simplest first; the number of free parameters orders them
CANDIDATES = {
    "exterior": MODELS["exterior"],
    "exterior + principal point": MODELS["exterior + principal point"],
    "exterior + interior + lens": MODELS["exterior + interior + lens (openptv2 selfcal)"],
}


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

    def text(self) -> str:
        head = " | ".join(f"matches at {b:g} px" for b in self.bands)
        rows = [f"{self.n_points} points of {self.n_frames} frames, {self.folds} folds of frames.", "",
                f"| model | free parameters | {head} | score | held-out residual px |",
                "|---|---|" + "---|" * len(self.bands) + "---|---|"]
        base = self.matches[NONE]
        for name in self.scores:
            cells = " | ".join(f"{int(m)} ({100 * (m / b - 1):+.0f} %)" if name != NONE else f"{int(m)}"
                               for m, b in zip(self.matches[name], base))
            se = float(np.std(self.scores[name], ddof=1) / np.sqrt(self.folds)) if self.folds > 1 else float("nan")
            mark = " **chosen**" if name == self.name else ""
            rows.append(f"| {name}{mark} | {self.free.get(name, 0)} | {cells} | "
                        f"{100 * np.mean(self.scores[name]):+.1f} ± {100 * se:.1f} % | {np.mean(self.residual[name]):.4f} |")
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
                 match_frames: int = 2, bands_px: tuple = BANDS_PX) -> Choice:
    """Cross-validate the camera models over the frames of ``store``; see the module text.
    ``match_frames``: frames of each held-out block that are matched again (the matching is the slow part)."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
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
    for k in range(folds):
        train, test = centre[fold_of != k], centre[fold_of == k]
        held = [f for i, f in enumerate(used) if i % folds == k][:match_frames]
        fitted = {NONE: cals}
        for name, free in models.items():
            fitted[name] = correct_with_fixed_points(cals, cpar, vpar, train, free=free, max_points=max_points).cals
        for name in names:
            residual[name][k] = robust_rms(loco_vectors(test, fitted[name], cpar, vpar), cap_px)
            counts[name][k] = consistent_matches(store, held, fitted[name], cpar, vpar, bands_px)
    scores = {n: np.mean(np.log((counts[n] + 1.0) / (counts[NONE] + 1.0)), axis=1) for n in names}
    free_counts = {name: len(free) for name, free in models.items()}
    common: dict[str, Any] = dict(residual=residual, matches={n: counts[n].sum(axis=0) for n in names},
                                  n_points=len(centre), n_frames=len(used), folds=folds, free=free_counts, bands=bands_px)
    best = max(models, key=lambda n: scores[n].mean())
    gain = float(np.exp(scores[best].mean()) - 1.0)
    if gain < min_gain:
        return Choice(NONE, scores, reason=f"The best model ({best}) gains {100 * gain:.1f} % < {100 * min_gain:.0f} %: "
                                           "no correction.", **common)
    chosen = best
    for name in sorted(models, key=lambda n: free_counts[n]):  # simplest first
        diff = scores[best] - scores[name]
        se = float(np.std(diff, ddof=1) / np.sqrt(folds)) if folds > 1 else 0.0
        if diff.mean() <= se:
            chosen = name
            break
    return Choice(chosen, scores, reason=f"Best: {best} ({100 * gain:.1f} % more consistent matches than as calibrated); "
                                         f"the simplest model within one standard error of it is {chosen}.", **common)


def corrected(choice: Choice, store: Any, frames: list, cals: list, cpar: Any, vpar: Any,
              models: dict | None = None, max_points: int = 6000) -> list:
    """The cameras fitted to all the points with the chosen model (a copy of ``cals`` if none was chosen)."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.correct import correct_with_fixed_points

    if choice.name == NONE:
        return [copy.deepcopy(c) for c in cals]
    clean = collect_clean_points(store, frames, len(cals))
    keep, _ = inlier_mask(clean["centre"], clean["pos"], cals, cpar)
    free = (models or CANDIDATES)[choice.name]
    return correct_with_fixed_points(cals, cpar, vpar, clean["centre"][keep], free=free, max_points=max_points).cals


def main(argv: list[str] | None = None) -> None:
    from openptv2.recorrespond import stored_frames
    from openptv2.vsc.heldout import load, split_frames

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--frames", type=int, default=40, help="frames to use, spread over the recording")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    s = load(args.yaml_file)
    frames = stored_frames(s.store, len(s.cals))
    use, _ = split_frames(frames, args.frames, 1)
    choice = choose_model(s.store, use, s.cals, s.cpar, s.vpar, folds=args.folds)
    print(choice.text())
    if args.out:
        Path(args.out).write_text(choice.text() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
