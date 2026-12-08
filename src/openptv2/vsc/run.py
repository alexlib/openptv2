"""Correct the cameras of a recording from its own particles, anchored to its calibration block.

One command for the correction that the study (docs/plans/2026-12-06-vsc-plan-small-changes.md) ended with:

1. the calibration block's dots are found in the calibration images and paired with their known positions
   (the anchors; without them the correction is consistency only and says so);
2. the camera model is chosen by cross-validation over frames and over block points (``vsc.select``): the most
   consistent four-camera matches, among the models that do not leave the left-out block points further from their
   known positions than the starting cameras (a change of the velocities above 1 % is warned about);
3. the cameras are fitted to the particles and the anchors with that model, all together (``vsc.correct.correct``;
   without a block, with the particle points held fixed), and the result is checked on frames the fit never saw;
4. the epipolar band that the corrected cameras need is measured from the matches (``vsc.autoband``);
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
from openptv2.vsc.anchors import Anchors, find_anchors


def check_on_unseen_frames(s: Any, cals: list, new: list, test: list, band_px: float | None = None) -> list:
    """Lines of the report about what the new cameras do on ``test`` frames that no fit used."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.frame import _triangulate, frame_error

    bands = select.BANDS_PX if band_px is None else tuple(sorted({*select.BANDS_PX, round(band_px, 2)}))
    before = select.consistent_matches(s.store, test, cals, s.cpar, s.vpar, bands)
    after = select.consistent_matches(s.store, test, new, s.cpar, s.vpar, bands)
    clean = collect_clean_points(s.store, test, len(cals))
    keep, _ = inlier_mask(clean["centre"], clean["pos"], cals, s.cpar)
    blobs = clean["centre"][keep]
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
    return lines


def how_well_determined(s: Any, choice: Any, train: list, test: list, anchors: Any, args: Any) -> list:
    """The bootstrap of ``vsc.trust`` for the chosen model, on blobs of the frames kept for the check."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.trust import bootstrap_correction

    clean = collect_clean_points(s.store, test, len(s.cals))
    keep, _ = inlier_mask(clean["centre"], clean["pos"], s.cals, s.cpar)
    blobs = clean["centre"][keep]
    try:
        t = bootstrap_correction(s.store, train, s.cals, s.cpar, s.vpar, select.CANDIDATES[choice.name], blobs, anchors=anchors,
                                 anchor_share=args.anchor_share, n=args.bootstrap)
    except ValueError as e:  # too few frames or points to resample
        return [f"Not computed: {e}."]
    return t.text().split("\n")


def matching_band(s: Any, cals: list, new: list, frames: list) -> tuple:
    """(report lines, measured band of the corrected cameras [px] or None)."""
    from openptv2.vsc.autoband import measure_band

    pitch = float(s.cpar.pix_x)
    now = float(s.vpar.eps0) / pitch
    try:
        before = measure_band(s.store, frames, cals, s.cpar, s.vpar)
        after = measure_band(s.store, frames, new, s.cpar, s.vpar)
    except ValueError as e:
        return [f"Not measured: {e}."], None
    return [f"The parameter file has criteria.eps0 = {float(s.vpar.eps0):.4f} mm ({now:.2f} px). The recording asks for "
            f"{before:.2f} px with the starting cameras and **{after:.2f} px with the corrected ones: "
            f"criteria.eps0 = {after * pitch:.4f}**.",
            "The narrower band belongs to the corrected cameras: do not use it with the old ones."], after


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
                             "(default 0.2; towards 1 the cameras follow the block, towards 0 the particles)")
    args = parser.parse_args(argv)
    if not 0.0 <= args.anchor_share < 1.0:
        parser.error("--anchor-share is a fraction between 0 and 1 (0.2 means 20 %)")
    warnings.simplefilter("ignore")
    yaml_path = Path(args.yaml_file).resolve()
    s = load(yaml_path)
    out = Path(args.out)
    frames = stored_frames(s.store, len(s.cals))
    train, test = split_frames(frames, args.frames, args.test)
    anchors: Anchors | None = None if args.no_anchors else find_anchors(yaml_path.parent, s.cals, s.cpar)
    tolerance = None if args.max_velocity_change < 0 else args.max_velocity_change
    choice = select.choose_model(s.store, train, s.cals, s.cpar, s.vpar, folds=args.folds, max_velocity_change=tolerance,
                                 anchors=anchors, anchor_share=args.anchor_share)
    parts = [f"# Camera correction of {yaml_path.name}", "",
             f"{len(train)} frames for the fit, {len(test)} further frames for the check. Fluid index n3 = {float(s.cpar.mm.n3)} "
             "(from the YAML, not fitted).", ""]
    if anchors is None:
        parts += ["**No calibration block was found: the correction is anchored to nothing.** It makes the cameras agree with "
                  "each other; where the volume lies is whatever the starting calibration said.", ""]
    else:
        parts += [f"The calibration block gives {len(anchors)} anchor points (seen by two cameras or more) and carries "
                  f"{100 * args.anchor_share:.0f} % of each camera's weight in the fits; the model choice leaves a fold of "
                  "them out each time and scores the cameras on them.", ""]
    parts += [choice.text(), ""]
    if choice.name == select.NONE:
        parts += ["No correction is written: the starting cameras stay."]
    else:
        new = select.corrected(choice, s.store, train, s.cals, s.cpar, s.vpar, anchors=anchors, anchor_share=args.anchor_share)
        band_lines, band = matching_band(s, s.cals, new, train[:12])
        parts += [f"## Check on {len(test)} frames the fit never saw", "", *check_on_unseen_frames(s, s.cals, new, test, band), ""]
        parts += ["## Matching band", "", *band_lines, ""]
        if args.bootstrap >= 4:
            parts += ["## How well is the correction determined", "", *how_well_determined(s, choice, train, test, anchors, args), ""]
        files = write_cameras(yaml_path.parent, new, out)
        parts += ["## Written", "", *[f"- {f}" for f in files], "", "## To use it", "",
                  "In a **copy** of the experiment folder (so that the old results stay):", "",
                  "1. copy these `.ori` and `.addpar` files over the ones in its calibration folder;"]
        if band is not None:
            parts += [f"2. set `criteria: eps0: {band * float(s.cpar.pix_x):.4f}` in its parameter file;"]
        parts += ["3. run correspondences and tracking again."]
    text = "\n".join(parts)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vsc_report.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
