"""Does a camera move during a run? Measure it from the tracers (step 1 of the plan
docs/plans/2026-12-06-vsc-plan-small-changes.md).

For the points seen by every camera, the blob in camera ``c`` is compared with the projection of the
position triangulated from the *other* cameras (leave-one-camera-out). Per frame these residual
vectors are reduced to an image shift, a rotation and a scale about the image centre (a robust
least-squares fit of a small 2D similarity). Their mean over time is a static calibration error;
their variation is camera (or window) motion if it is larger than the noise of a frame's estimate.

Only motion of a camera *relative to the others* is visible; a motion common to all cameras is not.

    uv run python -m openptv2.vsc.motion <parameters.yaml> [--first N --last M] [--out report.md]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.algorithms.constants import COORD_UNUSED
from openptv2.loco import pixels_to_flat, project_pixels


def loco_vectors(centre: np.ndarray, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    """(N, C, 2): blob minus the projection of the point triangulated without that camera [px]."""
    from openptv2.orientation import point_positions

    n, n_cams, _ = centre.shape
    flat = np.stack([pixels_to_flat(centre[:, c], cals[c], cpar) for c in range(n_cams)], axis=1)
    out = np.full((n, n_cams, 2), np.nan)
    for c in range(n_cams):
        held = flat.copy()
        held[:, c] = COORD_UNUSED
        pos, _ = point_positions(held, cpar, cals, vpar, method="lsq")
        out[:, c] = centre[:, c] - project_pixels(np.asarray(pos, float), cals[c], cpar)
    return out


def similarity_fit(xy: np.ndarray, r: np.ndarray, centre: np.ndarray, iterations: int = 3) -> tuple:
    """Fit r = t + (s I + w J)(xy - centre) robustly (Huber-like reweighting).
    Returns (shift (2,), rotation [rad, small], scale - 1, standard errors (4,), used)."""
    d = xy - centre
    a = np.zeros((2 * len(xy), 4))
    a[0::2, 0] = 1
    a[1::2, 1] = 1
    a[0::2, 2], a[1::2, 2] = d[:, 0], d[:, 1]  # scale
    a[0::2, 3], a[1::2, 3] = -d[:, 1], d[:, 0]  # rotation
    b = r.ravel()
    w = np.ones(len(b))
    for _ in range(iterations):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)
        res = b - a @ coef
        mad = 1.4826 * np.median(np.abs(res)) + 1e-9
        w = np.minimum(1.0, 2.0 * mad / np.maximum(np.abs(res), 1e-12))
    sigma2 = np.sum(w * res**2) / max(np.sum(w) - 4, 1)
    cov = sigma2 * np.linalg.pinv((a * w[:, None]).T @ a)
    return coef[:2], float(coef[3]), float(coef[2]), np.sqrt(np.diag(cov)), int(np.sum(w > 0.5) // 2)


@dataclass
class CameraMotion:
    camera: int
    frames: np.ndarray
    shift: np.ndarray  # (F, 2) px
    rotation: np.ndarray  # (F,) rad
    scale: np.ndarray  # (F,) relative
    shift_se: np.ndarray  # (F, 2) standard error of each frame's shift
    points: np.ndarray  # (F,) points used

    def static(self) -> np.ndarray:
        return np.asarray(np.nanmedian(self.shift, axis=0))

    def varying_rms(self) -> float:
        """RMS over time of the frame shifts about their mean [px]."""
        dev = self.shift - np.nanmean(self.shift, axis=0)
        return float(np.sqrt(np.nanmean(np.sum(dev**2, axis=1))))

    def noise_rms(self) -> float:
        """What the frame shifts would scatter by from the points' noise alone [px]."""
        return float(np.sqrt(np.nanmean(np.sum(self.shift_se**2, axis=1))))

    def halves_agree(self) -> float:
        """Correlation of the motion seen by the even and the odd points of each frame (filled in by
        :func:`camera_motion`): near 1 for real motion, near 0 for noise."""
        return float(getattr(self, "_split_corr", np.nan))

    def spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        """Frequencies [1/frame] and amplitude of the shift (x and y summed), mean removed."""
        dev = np.nan_to_num(self.shift - np.nanmean(self.shift, axis=0))
        amp = np.sqrt(np.abs(np.fft.rfft(dev[:, 0])) ** 2 + np.abs(np.fft.rfft(dev[:, 1])) ** 2) / len(dev)
        return np.fft.rfftfreq(len(dev)), amp


@dataclass
class MotionReport:
    cameras: list = field(default_factory=list)
    n_frames: int = 0
    mean_points: float = 0.0

    def text(self) -> str:
        lines = [f"Camera motion from the tracers: {self.n_frames} frames, {self.mean_points:.0f} points seen by all "
                 "cameras per frame (leave-one-camera-out residuals).", "",
                 "| camera | static shift px | varying shift RMS px | noise RMS px | split-half correlation | "
                 "rotation RMS urad | scale RMS 1e-6 | strongest period frames |",
                 "|---|---|---|---|---|---|---|---|"]
        for m in self.cameras:
            freq, amp = m.spectrum()
            k = int(np.argmax(amp[1:])) + 1 if len(amp) > 1 else 0
            period = f"{1 / freq[k]:.1f}" if k and freq[k] > 0 else "-"
            st = m.static()
            lines.append(f"| {m.camera + 1} | ({st[0]:+.3f}, {st[1]:+.3f}) | {m.varying_rms():.4f} | {m.noise_rms():.4f} | "
                         f"{m.halves_agree():.2f} | {1e6 * np.nanstd(m.rotation):.1f} | {1e6 * np.nanstd(m.scale):.1f} | "
                         f"{period} |")
        return "\n".join(lines)


def camera_motion(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, min_points: int = 30) -> MotionReport:
    """The per-frame motion of every camera, from the 4-camera points stored for ``frames``."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask

    n_cams = len(cals)
    clean = collect_clean_points(store, frames, n_cams)
    centre, frame_of = clean["centre"], clean["frame"]
    keep, _ = inlier_mask(centre, clean["pos"], cals, cpar)  # leave out the wrong matches
    centre, frame_of = centre[keep], frame_of[keep]
    vec = loco_vectors(centre, cals, cpar, vpar)
    image_centre = np.array([cpar.imx / 2, cpar.imy / 2])
    used = sorted(set(frame_of.tolist()))
    report = MotionReport(n_frames=len(used), mean_points=len(centre) / max(len(used), 1))
    for c in range(n_cams):
        rows: dict[str, list] = {name: [] for name in ("shift", "rot", "scale", "se", "n", "even", "odd")}
        for f in used:
            sel = np.flatnonzero(frame_of == f)
            ok = sel[np.isfinite(vec[sel, c]).all(axis=1)]
            if len(ok) < min_points:
                for k, v in (("shift", [np.nan] * 2), ("rot", np.nan), ("scale", np.nan), ("se", [np.nan] * 4),
                             ("n", 0), ("even", [np.nan] * 2), ("odd", [np.nan] * 2)):
                    rows[k].append(v)
                continue
            shift, rot, scale, se, n = similarity_fit(centre[ok, c], vec[ok, c], image_centre)
            rows["shift"].append(shift)
            rows["rot"].append(rot)
            rows["scale"].append(scale)
            rows["se"].append(se)
            rows["n"].append(n)
            rows["even"].append(similarity_fit(centre[ok[0::2], c], vec[ok[0::2], c], image_centre)[0])
            rows["odd"].append(similarity_fit(centre[ok[1::2], c], vec[ok[1::2], c], image_centre)[0])
        m = CameraMotion(c, np.array(used), np.array(rows["shift"], float), np.array(rows["rot"], float),
                         np.array(rows["scale"], float), np.array(rows["se"], float)[:, :2], np.array(rows["n"]))
        even, odd = np.array(rows["even"], float), np.array(rows["odd"], float)
        ok = np.isfinite(even).all(axis=1) & np.isfinite(odd).all(axis=1)
        if ok.sum() > 3:
            e, o = even[ok] - even[ok].mean(0), odd[ok] - odd[ok].mean(0)
            m._split_corr = float(np.sum(e * o) / np.sqrt(np.sum(e**2) * np.sum(o**2)))  # type: ignore[attr-defined]
        report.cameras.append(m)
    return report


def main(argv: list[str] | None = None) -> None:
    from openptv2.recorrespond import load_parameters
    from openptv2.storage import RunStore
    from openptv2.storage.run_store import find_existing_store

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    parser.add_argument("--out", help="write the report (and a .npz of the time series) here")
    args = parser.parse_args(argv)
    yaml_path = Path(args.yaml_file).resolve()
    cpar, vpar, cals, _ = load_parameters(yaml_path)
    found = find_existing_store(str(yaml_path)) or find_existing_store(str(yaml_path.parent))
    if found is None:
        parser.error(f"no run store next to {yaml_path}")
    store = RunStore(found, mode="r")
    frames = [f for f in store.frames() if (args.first is None or f >= args.first) and (args.last is None or f <= args.last)]
    report = camera_motion(store, frames, cals, cpar, vpar)
    attribution = attribute_motion(store, frames, cals, cpar, vpar)
    print(report.text())
    print()
    print(attribution.text())
    if args.out:
        Path(args.out).write_text(report.text() + "\n\n" + attribution.text() + "\n", encoding="utf-8")
        np.savez(Path(args.out).with_suffix(".npz"), **{f"cam{m.camera + 1}_{k}": getattr(m, k) for m in report.cameras
                                                        for k in ("frames", "shift", "rotation", "scale", "shift_se", "points")})



def _triangulate_all(centre: np.ndarray, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    from openptv2.orientation import point_positions

    flat = np.stack([pixels_to_flat(centre[:, c], cals[c], cpar) for c in range(len(cals))], axis=1)
    return np.asarray(point_positions(flat, cpar, cals, vpar, method="lsq")[0], float)


def single_camera_shifts(centre: np.ndarray, cals: list, cpar: Any, vpar: Any, camera: int,
                         iterations: int = 3) -> tuple[np.ndarray, float, float, float]:
    """The image shift of ``camera`` alone that best explains one frame's points (the others held):
    alternately triangulate with that camera's blobs shifted back, and take the median residual.
    Returns (shift (2,), RMS residual of all cameras before, after, standard error of the shift) [px]."""
    shift = np.zeros(2)
    work = centre.copy()

    def rms(points: np.ndarray, obs: np.ndarray) -> float:
        r = np.stack([obs[:, c] - project_pixels(points, cals[c], cpar) for c in range(len(cals))], axis=1)
        return float(np.sqrt(np.nanmean(np.sum(r**2, axis=2))))

    before = rms(_triangulate_all(centre, cals, cpar, vpar), centre)
    for _ in range(iterations):
        work[:, camera] = centre[:, camera] - shift
        pts = _triangulate_all(work, cals, cpar, vpar)
        shift = shift + np.nanmedian(work[:, camera] - project_pixels(pts, cals[camera], cpar), axis=0)
    work[:, camera] = centre[:, camera] - shift
    pts = _triangulate_all(work, cals, cpar, vpar)
    resid = work[:, camera] - project_pixels(pts, cals[camera], cpar)
    spread = 1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid, axis=0)), axis=0)
    se = float(np.sqrt(np.sum((1.2533 * spread) ** 2) / max(len(resid), 1)))  # of the median, both axes
    return shift, before, rms(pts, work), se


@dataclass
class Attribution:
    """For each camera, the hypothesis "only this camera moved": its shift per frame, whether its
    frame-to-frame variation is above the noise, and how much of the residual it removes."""

    frames: np.ndarray
    shifts: np.ndarray  # (C, F, 2)
    noise: np.ndarray  # (C,) RMS standard error of a frame's shift [px]
    gain: np.ndarray  # (C,) mean reduction of the squared RMS residual of all cameras [px^2]

    def varying(self, c: int) -> float:
        dev = self.shifts[c] - np.nanmean(self.shifts[c], axis=0)
        return float(np.sqrt(np.nanmean(np.sum(dev**2, axis=1))))

    def moving(self, threshold: float = 2.0) -> list:
        """Cameras whose motion is above ``threshold`` times the noise, best explaining first; when one
        camera moves, the hypotheses of the others pick up part of it too, so only the first is named."""
        above = [c for c in range(len(self.noise)) if self.varying(c) > threshold * self.noise[c]]
        return sorted(above, key=lambda c: -self.gain[c])[:1]

    def text(self) -> str:
        rows = ["| hypothesis: only camera k moved | its shift RMS about the mean px | noise px | ratio | "
                "residual removed px^2 |", "|---|---|---|---|---|"]
        for c in range(len(self.noise)):
            rows.append(f"| {c + 1} | {self.varying(c):.4f} | {self.noise[c]:.4f} | "
                        f"{self.varying(c) / max(self.noise[c], 1e-12):.2f} | {self.gain[c]:.2e} |")
        moving = self.moving()
        rows += ["", f"Moving camera: {moving[0] + 1}." if moving else "No camera moves beyond the noise."]
        return "\n".join(rows)


def attribute_motion(store: Any, frames: list, cals: list, cpar: Any, vpar: Any, min_points: int = 30) -> Attribution:
    """Which camera moved? The leave-one-camera-out shifts of :func:`camera_motion` leak a moving
    camera's motion into the others (their points are triangulated with it). Here each camera is
    tried alone: its per-frame shift is fitted with the others held; a camera moves if its shift
    varies beyond the noise, and the one whose hypothesis removes most of the residual is named. A
    motion common to all cameras stays invisible."""
    from openptv2.calibration_consistency import collect_clean_points, inlier_mask

    n_cams = len(cals)
    clean = collect_clean_points(store, frames, n_cams)
    keep, _ = inlier_mask(clean["centre"], clean["pos"], cals, cpar)
    centre, frame_of = clean["centre"][keep], clean["frame"][keep]
    used = sorted(set(frame_of.tolist()))
    shifts = np.full((n_cams, len(used), 2), np.nan)
    se = np.full((n_cams, len(used)), np.nan)
    gain = np.full((n_cams, len(used)), np.nan)
    for i, f in enumerate(used):
        sel = frame_of == f
        if sel.sum() < min_points:
            continue
        for c in range(n_cams):
            s, b0, b1, err = single_camera_shifts(centre[sel], cals, cpar, vpar, c)
            shifts[c, i], gain[c, i], se[c, i] = s, b0**2 - b1**2, err
    return Attribution(np.array(used), shifts, np.sqrt(np.nanmean(se**2, axis=1)), np.nanmean(gain, axis=1))


if __name__ == "__main__":
    main()
