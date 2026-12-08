"""Does a correction of the cameras help frames it was not fitted on? (steps 4 and 5 of
docs/plans/2026-12-06-vsc-plan-small-changes.md)

The cameras are corrected with the points of some frames held fixed (``vsc.correct``), then the
other frames are matched again with the starting and with each corrected set of cameras. Reported:
four-camera matches, reprojection and leave-one-camera-out residuals, how far the 3D points moved
(split into shift, rotation, scale, linear and non-linear parts: a correction must not move the
volume), and with ``--track`` the tracks the tracker makes from each.

    uv run python -m openptv2.vsc.heldout <parameters.yaml> [--train 40] [--test 6] [--track 500:60]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.vsc.frame import MODELS

VARIANTS = {
    "exterior": "exterior",
    "exterior + principal point": "exterior + principal point",
    "exterior + interior + lens": "exterior + interior + lens (openptv2 selfcal)",
}


@dataclass
class Setting:
    """Everything one experiment needs."""

    store: Any
    cpar: Any
    vpar: Any
    cals: list
    params: dict


def split_frames(frames: list, n_train: int, n_test: int) -> tuple[list, list]:
    """Training frames spread over the recording and test frames in between (never the same)."""
    train = frames[:: max(len(frames) // n_train, 1)][:n_train]
    rest = [f for f in frames if f not in set(train)]
    return train, rest[:: max(len(rest) // n_test, 1)][:n_test]


def correct_variants(s: Setting, train: list, models: dict | None = None) -> dict:
    """{name: cameras} for the starting cameras and each camera model fitted to the ``train`` points."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask
    from openptv2.vsc.correct import correct_with_fixed_points

    clean = collect_clean_points(s.store, train, len(s.cals))
    keep, _ = inlier_mask(clean["centre"], clean["pos"], s.cals, s.cpar)
    out = {"as calibrated": s.cals}
    for name, key in (models or VARIANTS).items():
        out[name] = correct_with_fixed_points(s.cals, s.cpar, s.vpar, clean["centre"][keep], free=MODELS[key]).cals
    return out


def _blobs(s: Setting, frame: int, ids: np.ndarray) -> np.ndarray:
    """(N, C, 2) pixel positions of the matched blobs (rows with every camera present)."""
    tg = [np.asarray(s.store.root[f"targets/cam_{c}/frame_{frame:06d}"]) for c in range(len(s.cals))]
    return np.stack([tg[c][ids[:, c], 1:3] for c in range(len(s.cals))], axis=1)


def yield_table(s: Setting, variants: dict, test: list, bands_px: tuple = (0.5, 1.0, 2.0)) -> str:
    from openptv2.loco import project_pixels
    from openptv2.recorrespond import correspond_frame
    from openptv2.vsc.motion import loco_vectors

    rows = ["| cameras | band px | 4-camera matches/frame | 3-camera | median reprojection RMS px | 90th pct | "
            "share > 1 px | median leave-one-out px |", "|---|---|---|---|---|---|---|---|"]
    original = float(s.vpar.eps0)
    try:
        for name, cals in variants.items():
            for band in bands_px:
                s.vpar.eps0 = band * float(s.cpar.pix_x)
                n4 = n3 = 0
                rms: list = []
                loco: list = []
                for f in test:
                    pos, ids = correspond_frame(s.store, f, s.cpar, cals, s.vpar)
                    ids, count = np.asarray(ids), (np.asarray(ids) >= 0).sum(axis=1)
                    n3 += int((count == 3).sum())
                    full = count == len(cals)
                    n4 += int(full.sum())
                    if full.any():
                        px = _blobs(s, f, ids[full])
                        rms.append(np.sqrt(np.mean([np.sum((px[:, c] - project_pixels(pos[full], cals[c], s.cpar)) ** 2, axis=1)
                                                    for c in range(len(cals))], axis=0)))
                        loco.append(np.linalg.norm(loco_vectors(px, cals, s.cpar, s.vpar), axis=2))
                r, lo = np.concatenate(rms), np.concatenate(loco)
                rows.append(f"| {name} | {band:g} | {n4 / len(test):.0f} | {n3 / len(test):.0f} | {np.median(r):.3f} | "
                            f"{np.percentile(r, 90):.3f} | {100 * (r > 1).mean():.1f} % | {np.nanmedian(lo):.3f} |")
    finally:
        s.vpar.eps0 = original
    return "\n".join(rows)


def change_table(s: Setting, variants: dict, test: list, band_px: float = 1.0) -> str:
    """How far the corrected cameras move the same blobs in 3D, by kind (um)."""
    from openptv2.loco import pixels_to_flat
    from openptv2.orientation import point_positions
    from openptv2.recorrespond import correspond_frame
    from openptv2.vsc.frame import frame_error

    original = float(s.vpar.eps0)
    s.vpar.eps0 = band_px * float(s.cpar.pix_x)
    try:
        blobs = []
        for f in test:
            _, ids = correspond_frame(s.store, f, s.cpar, s.cals, s.vpar)
            ids = np.asarray(ids)[:, : len(s.cals)]
            blobs.append(_blobs(s, f, ids[(ids >= 0).all(axis=1)]))
    finally:
        s.vpar.eps0 = original
    px = np.concatenate(blobs)

    def triangulate(cals: list) -> np.ndarray:
        flat = np.stack([pixels_to_flat(px[:, c], cals[c], s.cpar) for c in range(len(cals))], axis=1)
        return np.asarray(point_positions(flat, s.cpar, cals, s.vpar, method="lsq")[0], float)

    start = triangulate(s.cals)
    rows = ["| cameras | total | after shift+rotation | after scale | after linear part | scale - 1 | mean shift (mm) |",
            "|---|---|---|---|---|---|---|"]
    for name, cals in variants.items():
        if name == "as calibrated":
            continue
        now = triangulate(cals)
        e = frame_error(now, start)
        rows.append(f"| {name} | {e.total:.0f} | {e.after_rigid:.0f} | {e.after_similarity:.0f} | {e.after_affine:.0f} | "
                    f"{e.scale - 1:+.5f} | {(now - start).mean(axis=0).round(3)} |")
    return "\n".join(rows)


def track_lengths(path: Path) -> tuple[np.ndarray, int]:
    """Lengths of the tracks stored in ``path`` (``linkage`` ptv_is) and the number of frames."""
    from openptv2.storage import RunStore

    st = RunStore(path, mode="r")
    frames = sorted(st.frames())
    link = {f: st.read_linkage(f) for f in frames}
    lengths = []
    for f in frames:
        for a in range(len(link[f][1])):
            if link[f][0][a] >= 0:
                continue
            n, g, r = 1, f, a
            while g + 1 in link and r < len(link[g][1]) and link[g][1][r] >= 0:
                r, g, n = int(link[g][1][r]), g + 1, n + 1
            lengths.append(n)
    return np.array(lengths), len(frames)


def track_table(s: Setting, variants: dict, window: list, band_px: float = 1.0) -> str:
    """Track the ``window`` frames matched with each set of cameras (3 or more cameras per point)."""
    from openptv2.plugins.two_phase_tracking import track_store
    from openptv2.recorrespond import correspond_frame, write_store
    from openptv2.storage import RunStore

    original = float(s.vpar.eps0)
    s.vpar.eps0 = band_px * float(s.cpar.pix_x)
    rows = ["| cameras | points/frame | long tracks (>= 20 frames) | mean length of tracks >= 5 | "
            "share of points in tracks >= 10 | points in tracks of 1-2 frames /frame |", "|---|---|---|---|---|---|"]
    folder = Path(tempfile.mkdtemp())
    try:
        for i, (name, cals) in enumerate(variants.items()):
            results = {f: correspond_frame(s.store, f, s.cpar, cals, s.vpar, min_cams=3) for f in window}
            path = folder / f"{i}.zarr"
            dst = RunStore(path, mode="w")
            write_store(s.store, dst, results)
            with contextlib.redirect_stdout(io.StringIO()):
                track_store(dst, window, dict(s.params.get("track", {})), cals, s.cpar)
            lengths, n = track_lengths(path)
            rows.append(f"| {name} | {lengths.sum() / n:.0f} | {(lengths >= 20).sum()} | {lengths[lengths >= 5].mean():.1f} | "
                        f"{100 * lengths[lengths >= 10].sum() / lengths.sum():.1f} % | {lengths[lengths <= 2].sum() / n:.0f} |")
    finally:
        s.vpar.eps0 = original
        shutil.rmtree(folder, ignore_errors=True)
    return "\n".join(rows)


def load(yaml_file: str | Path) -> Setting:
    from openptv2.recorrespond import load_parameters
    from openptv2.storage import RunStore
    from openptv2.storage.run_store import find_existing_store

    path = Path(yaml_file).resolve()
    cpar, vpar, cals, params = load_parameters(path)
    found = find_existing_store(str(path)) or find_existing_store(str(path.parent))
    if found is None:
        raise SystemExit(f"no run store next to {path}")
    return Setting(RunStore(found, mode="r"), cpar, vpar, cals, params)


def main(argv: list[str] | None = None) -> None:
    from openptv2.recorrespond import stored_frames

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--train", type=int, default=40, help="frames to fit the cameras on")
    parser.add_argument("--test", type=int, default=6, help="other frames to match again")
    parser.add_argument("--track", metavar="FIRST:COUNT", help="also track COUNT frames from index FIRST (not used for fitting)")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    s = load(args.yaml_file)
    frames = stored_frames(s.store, len(s.cals))
    window: list = []
    if args.track:
        first, count = (int(v) for v in args.track.split(":"))
        window = frames[first:first + count]
        frames = [f for f in frames if f not in set(window)]
    train, test = split_frames(frames, args.train, args.test)
    variants = correct_variants(s, train)
    parts = [f"Cameras fitted on {len(train)} frames, matched again on {len(test)} others.", "",
             yield_table(s, variants, test), "", "3D change of the same blobs (um):", "", change_table(s, variants, test)]
    if window:
        parts += ["", f"Tracks over frames {window[0]}..{window[-1]} (not used for fitting):", "", track_table(s, variants, window)]
    text = "\n".join(parts)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
