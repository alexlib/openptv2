"""Correct the cameras of a recording from its own particles, anchored to its calibration block.

One command for the correction that the study (docs/plans/2026-12-06-vsc-plan-small-changes.md) ended with:

1. the calibration block's dots are found in the calibration images and paired with their known positions
   (the anchors; without them, or with a block too flat to give depth, the correction is consistency only and says so);
   the particles are matched again with a first correction, twice: matches made with wrong cameras are few and biased;
2. the camera model is chosen by cross-validation over frames and over block points (``vsc.select``): the most
   consistent four-camera matches, among the models that do not move the cameras far off the left-out block points
   (a change of the velocities above 1 % is warned about);
3. the cameras are fitted to the particles and the anchors with that model, all together (``vsc.correct.correct``;
   without a block, with the particle points held fixed), and the result is checked on frames the fit never saw;
4. the epipolar band that the corrected cameras need is measured from the matches (``vsc.autoband``), and what the
   camera model could not describe is measured too (``vsc.leftover``);
5. corrected ``camN.tif.ori`` / ``.addpar`` files and a report, with the two settings to change, are written to
   ``--out``; the experiment's own calibration files, parameter file and run store are never touched. The fluid's
   refractive index is not fitted: it stays what the YAML says.

    uv run python -m openptv2.vsc.run <parameters.yaml> --out <folder> [--frames 40] [--folds 4]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

from openptv2.vsc import select
from openptv2.vsc.anchors import FEW_POINTS, MIN_DEPTH_RATIO, Anchors, find_anchors

#: band of the matches the fits are fed with [px]: wide enough for a first correction, narrow enough to keep ghosts out
#: (at 2 px the full camera model went astray on one real recording; at 1-1.5 px it agrees with its twin recording)
REMATCH_PX = 1.5


def usable_block(anchors: Anchors | None, share: float) -> tuple:
    """(anchors to use or None, lines for the report)."""
    if anchors is None:
        return None, ["**No calibration block is used: the correction is anchored to nothing.** It makes the cameras agree "
                      "with each other; where the volume lies is whatever the starting calibration said."]
    flat = anchors.depth_ratio()
    if flat < MIN_DEPTH_RATIO:
        return None, [f"**The calibration block is not used: its {len(anchors)} points are too flat** (thinnest over widest "
                      f"extent {flat:.2f}, need {MIN_DEPTH_RATIO:g}), so they cannot say where the volume is in depth, and "
                      "fitting to them can make it worse. The correction makes the cameras agree with each other only."]
    lines = [f"The calibration block gives {len(anchors)} anchor points (seen by two cameras or more) and carries "
             f"{100 * share:.0f} % of each camera's weight in the fits; the model choice leaves a fold of them out each "
             "time and scores the cameras on them. An error in the block's own coordinates (a plane's depth) goes into "
             "the result: nothing here can see it."]
    if len(anchors) < FEW_POINTS:
        lines.append(f"**Only {len(anchors)} block points:** the frame they give is weak (under {FEW_POINTS}).")
    return anchors, lines


def fit_points_of(s: Any, frames: list, anchors: Any, share: float, rounds: int = 2) -> tuple:
    """(blobs, frame of each) to fit the cameras to: the stored matches, then matched again with the cameras of a first
    correction. Matches made with wrong cameras are few and come from where those cameras happen to agree."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.autoband import matched_points
    from openptv2.vsc.correct import correct

    clean = collect_clean_points(s.store, frames, len(s.cals))
    keep, _ = inlier_mask(clean["centre"], clean["pos"], s.cals, s.cpar)
    points = clean["centre"][keep], clean["frame"][keep]
    if len(points[0]) < 200:  # the stored matching found next to nothing: look wider
        points = matched_points(s.store, frames, s.cals, s.cpar, s.vpar, 2 * REMATCH_PX)
    if len(points[0]) < 200:
        raise ValueError(f"only {len(points[0])} particles are seen consistently by all cameras: the cameras are too far "
                         "off for a correction from particles; calibrate again")
    per_camera = anchors.per_camera() if anchors is not None else None
    for _ in range(rounds):
        first = correct(s.cals, s.cpar, s.vpar, points[0], anchors=per_camera, anchor_share=share).cals
        again = matched_points(s.store, frames, first, s.cpar, s.vpar, REMATCH_PX)
        if len(again[0]) < len(points[0]):
            break
        points = again
    return points


def leftover_lines(s: Any, new: list, frames: list) -> list:
    from openptv2.vsc.autoband import matched_points
    from openptv2.vsc.leftover import LIMIT_PX, systematic_residual

    value = systematic_residual(matched_points(s.store, frames, new, s.cpar, s.vpar, REMATCH_PX)[0], new, s.cpar, s.vpar)
    if value != value:  # NaN
        return ["Not measured: too few particles."]
    lines = [f"Residual shared by neighbouring particles after the correction: {value:.3f} px (limit {LIMIT_PX:g})."]
    if value > LIMIT_PX:
        lines.append("**Warning: the camera model does not describe all of this rig** (a curved or uneven surface in the "
                     "light path, lens distortion it has no terms for, blob centres biased differently across the image, or "
                     "cameras that move during the recording). The matches may improve, but the 3D positions keep an error "
                     "that varies from place to place.")
    return lines


def check_on_unseen_frames(s: Any, cals: list, new: list, test: list, band_px: float | None = None) -> tuple:
    """(lines of the report about what the new cameras do on ``test`` frames that no fit used, whether they find fewer
    consistent matches there than the starting cameras at the 1 px band)."""
    from openptv2.vsc.autoband import matched_points
    from openptv2.vsc.frame import _triangulate, frame_error

    bands = select.BANDS_PX if band_px is None else tuple(sorted({*select.BANDS_PX, round(band_px, 2)}))
    before = select.consistent_matches(s.store, test, cals, s.cpar, s.vpar, bands)
    after = select.consistent_matches(s.store, test, new, s.cpar, s.vpar, bands)
    blobs = matched_points(s.store, test, new, s.cpar, s.vpar, REMATCH_PX)[0]
    lines = ["| band px | " + " | ".join(f"{b:g}" for b in bands) + " |", "|---|" + "---|" * len(bands),
             "| consistent matches, starting cameras | " + " | ".join(f"{int(x)}" for x in before) + " |",
             "| consistent matches, corrected cameras | " + " | ".join(f"{int(a)} ({100 * (a / max(b, 1) - 1):+.0f} %)" for a, b in zip(after, before, strict=True)) + " |"]
    if len(blobs) >= 8:
        effect = select.velocity_effect(blobs, cals, new, s.cpar, s.vpar)
        old_x, new_x = _triangulate(blobs, cals, s.cpar, s.vpar), _triangulate(blobs, new, s.cpar, s.vpar)
        e = frame_error(new_x, old_x)
        lines += ["", f"The tracer points move by {e.total:.0f} um (after a shift and rotation {e.after_rigid:.0f}, after a "
                      f"uniform scale {e.after_similarity:.0f}, after a linear map {e.after_affine:.0f}; scale {e.scale - 1:+.5f}).",
                  f"The velocities change by {100 * effect.scale:+.2f} % in scale, {100 * effect.anisotropic:.2f} % in the rest of the "
                  f"mean gradient, {100 * effect.varying:.2f} % from place to place."]
    one = bands.index(1.0)
    return lines, bool(after[one] < before[one])


def how_well_determined(s: Any, choice: Any, train: list, test: list, anchors: Any, args: Any, new: list,
                        points: tuple) -> list:
    """The bootstrap of ``vsc.trust`` for the chosen model, on blobs of the frames kept for the check."""
    from openptv2.vsc.autoband import matched_points
    from openptv2.vsc.trust import bootstrap_correction

    blobs = matched_points(s.store, test, new, s.cpar, s.vpar, REMATCH_PX)[0]
    try:
        t = bootstrap_correction(s.store, train, s.cals, s.cpar, s.vpar, select.CANDIDATES[choice.name], blobs, anchors=anchors,
                                 anchor_share=args.anchor_share, n=args.bootstrap, points=points)
    except ValueError as e:  # too few frames or points to resample
        return [f"Not computed: {e}."]
    return t.text().split("\n")


def matching_band(s: Any, cals: list, new: list | None, frames: list) -> tuple:
    """(report lines, band to set [px] or None). ``new``: the corrected cameras, None when there is no correction."""
    from openptv2.vsc.autoband import MAX_TAIL, WIDEST_PX, measure_band, tail_ratio

    pitch = float(s.cpar.pix_x)
    now = float(s.vpar.eps0) / pitch
    head = f"The parameter file has criteria.eps0 = {float(s.vpar.eps0):.4f} mm ({now:.2f} px)."
    try:
        before = measure_band(s.store, frames, cals, s.cpar, s.vpar)
    except ValueError as e:
        before = None
        if new is None:
            return [head, f"Not measured: {e}."], None
    if new is None:
        band = float(before or 0.0)  # not None here: that case has returned above
        head += f" The recording asks for **{band:.2f} px** with the starting cameras (no correction)."
    else:
        try:
            band = measure_band(s.store, frames, new, s.cpar, s.vpar)
        except ValueError as e:
            return [head, f"Not measured: {e}."], None
        with_old = f"{before:.2f} px with the starting cameras and " if before is not None else ""
        head += f" The recording asks for {with_old}**{band:.2f} px with the corrected ones**."
    if band > WIDEST_PX:
        return [head, f"**Do not set this band:** above {WIDEST_PX:g} px the cameras disagree so much that many matches "
                      "are ghosts. Improve the calibration first."], None
    tail = tail_ratio(s.store, frames, cals if new is None else new, s.cpar, s.vpar)
    if tail > MAX_TAIL:
        return [head, f"**Do not set this band; keep criteria.eps0 as it is.** The distances of the matches from their "
                      f"epipolar lines have a long tail (95th percentile {tail:.1f} times the median; {2.9:g} for normally "
                      "spread errors): most blobs agree very closely, some much less, and a band from the median would "
                      "lose the latter. Choose the band with a ground-truth or tracking test instead."], None
    advice = f"Set criteria.eps0 = {band * pitch:.4f}."
    if new is not None:
        advice += " This band belongs to the corrected cameras: do not use it with the old ones."
    return [head, advice], band


def write_cameras(base: Path, new: list, out: Path) -> list:
    """``camN.tif.ori`` / ``.addpar`` of the corrected cameras in ``out``, named as in the experiment."""
    from openptv2.autocalibration import cam_files

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for c, cal in enumerate(new):
        _img, ori, addpar = cam_files(base, c)
        cal.write(str(out / ori.name).encode(), str(out / addpar.name).encode())
        written += [out / ori.name, out / addpar.name]
    return written


def main(argv: list[str] | None = None) -> None:
    from openptv2.recorrespond import stored_frames
    from openptv2.vsc.heldout import load, split_frames

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--out", required=True, help="folder for the corrected camera files and the report")
    parser.add_argument("--frames", type=int, default=40, help="frames used for the fit, spread over the recording")
    parser.add_argument("--test", type=int, default=4, help="further frames kept for the check")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--max-velocity-change", type=float, default=select.MAX_VELOCITY_CHANGE,
                        help="warn when the correction changes velocities by more than this fraction (negative: off)")
    parser.add_argument("--no-anchors", action="store_true", help="do not use the calibration block")
    parser.add_argument("--bootstrap", type=int, default=12, help="fits to random halves of the data to see how well the "
                        "correction is determined (0: skip)")
    parser.add_argument("--anchor-share", type=float, default=select.ANCHOR_SHARE,
                        help="the share of each camera's weight that the calibration block carries against the particles "
                             "(default 0.05; towards 1 the cameras follow the block, towards 0 the particles)")
    args = parser.parse_args(argv)
    if not 0.0 < args.anchor_share < 1.0:
        parser.error("--anchor-share is a fraction between 0 and 1 (0.05 means 5 %); to leave the block out, use --no-anchors")
    warnings.simplefilter("ignore")
    yaml_path = Path(args.yaml_file).resolve()
    s = load(yaml_path)
    out = Path(args.out)
    frames = stored_frames(s.store, len(s.cals))
    train, test = split_frames(frames, args.frames, args.test)
    found = None if args.no_anchors else find_anchors(yaml_path.parent, s.cals, s.cpar)
    anchors, block_lines = usable_block(found, args.anchor_share)
    parts = [f"# Camera correction of {yaml_path.name}", "",
             f"{len(train)} frames for the fit, {len(test)} further frames for the check. Fluid index n3 = {float(s.cpar.mm.n3)} "
             "(from the YAML, not fitted).", "", *block_lines, ""]
    try:
        points = fit_points_of(s, train, anchors, args.anchor_share)
    except ValueError as e:
        parts += [f"**No correction: {e}.**"]
        points = None
    if points is not None:
        tolerance = None if args.max_velocity_change < 0 else args.max_velocity_change
        choice = select.choose_model(s.store, train, s.cals, s.cpar, s.vpar, folds=args.folds, max_velocity_change=tolerance,
                                     anchors=anchors, anchor_share=args.anchor_share, points=points)
        parts += [choice.text(), ""]
        new = None
        if choice.name == select.NONE:
            parts += ["No correction is written: the starting cameras stay.", ""]
        else:
            new = select.corrected(choice, s.store, train, s.cals, s.cpar, s.vpar, anchors=anchors,
                                   anchor_share=args.anchor_share, points=points)
        check: list = []
        if new is not None:
            check, worse = check_on_unseen_frames(s, s.cals, new, test)
            if worse:
                parts += [f"## Check on {len(test)} frames the fit never saw", "", *check, "",
                          "**No correction is written:** on these frames the new cameras find fewer consistent matches than "
                          "the starting ones. The starting cameras stay.", ""]
                new, check = None, []
        band_lines, band = matching_band(s, s.cals, new, train[:12])
        if new is not None:
            parts += [f"## Check on {len(test)} frames the fit never saw", "", *check, ""]
            parts += ["## What the camera model could not describe", "", *leftover_lines(s, new, train[:12]), ""]
        parts += ["## Matching band", "", *band_lines, ""]
        if new is not None:
            if args.bootstrap >= 4:
                parts += ["## How well is the correction determined", "",
                          *how_well_determined(s, choice, train, test, anchors, args, new, points), ""]
            files = write_cameras(yaml_path.parent, new, out)
            parts += ["## Written", "", *[f"- {f}" for f in files], "", "## To use it", "",
                      "In a **copy** of the experiment folder (so that the old results stay):", "",
                      "- copy these `.ori` and `.addpar` files over the ones in its calibration folder;"]
            if band is not None:
                parts += [f"- set `criteria: eps0: {band * float(s.cpar.pix_x):.4f}` in its parameter file;"]
            parts += ["- run correspondences and tracking again."]
    text = "\n".join(parts)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vsc_report.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
