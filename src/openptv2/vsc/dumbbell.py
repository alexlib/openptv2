"""A dumbbell as an independent length check in the measurement volume (synthetic model and analysis).

A dumbbell is two points a known distance ``L`` apart, joined rigidly, moved through the flow volume. Its measured
length is an independent check of the 3D scale *where the tracers are*, which a calibration block 30-80 mm away
cannot give. Triangulated with the cameras under test, every pose gives a length and an orientation; with the
relative length error ``e = |X_B - X_A| / L - 1`` and the pose's direction ``u`` (unit vector, world axes), a stretch of the
volume by ``s_xy`` across and ``s_z`` along the viewing axis (world z) gives ``|X_B - X_A|^2 = L^2 (s_xy^2 (1 - u_z^2) +
s_z^2 u_z^2)``, so to first order

    e = (s_xy - 1) + (s_z - s_xy) u_z^2,

a straight line in ``u_z^2``: the intercept is the scale across the viewing axis, intercept plus slope the scale
along it. A shift of the volume leaves every length alone, which is why a camera drift (a nearly pure shift) is not
seen: it does not change any velocity either.

The data format is ``selfcal.Dumbbell`` (``obs_px`` of shape (K, 2, C, 2), NaN where a camera has no blob), so the
same :func:`analyse` runs on a real recording read with ``selfcal.dumbbell_from_store``.

    uv run python -m openptv2.vsc.dumbbell [--experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax]

A real dumbbell recording (detection done, exactly two blobs per camera in a frame; the parameter file of the dumbbell
recording, whose cameras are the ones under test), against corrected cameras from ``vsc.run``:

    uv run python -m openptv2.vsc.dumbbell --recording <dumbbell parameters.yaml> --length 20 [--cameras <vsc.run --out>]
"""

from __future__ import annotations

import argparse
import contextlib
import io
from dataclasses import dataclass
from typing import Any

import numpy as np

from openptv2.algorithms.constants import COORD_UNUSED
from openptv2.loco import pixels_to_flat


@dataclass
class Poses:
    """Where the dumbbell was: the observations in ``selfcal.Dumbbell`` form, and (for a synthetic case) the truth."""

    obs_px: np.ndarray  # (K, 2, C, 2)
    length_mm: float
    xyz: np.ndarray | None = None  # (K, 2, 3) true positions, synthetic only


def make_poses(setup: Any, truth: Any, length_mm: float = 20.0, n: int = 300, seed: int = 0, min_cams: int = 3) -> Poses:
    """``n`` poses of a dumbbell of ``length_mm`` in the measured volume of ``setup`` (``benchmark.Setup``), seen by the
    truth rig with the setup's centroid noise and detection probability; a pose needs both ends in ``min_cams`` cameras."""
    rng = np.random.default_rng(seed)
    box = np.asarray(setup.box, float)
    half = 0.5 * length_mm
    centre = rng.uniform(box[:, 0] + half, box[:, 1] - half, (4 * n, 3))
    u = rng.normal(size=(4 * n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    xyz = np.stack([centre - half * u, centre + half * u], axis=1)  # (4n, 2, 3)
    px = truth.observe(xyz.reshape(-1, 3), setup.noise_px, rng).reshape(len(xyz), 2, -1, 2)
    seen = np.isfinite(px[..., 0]) & (rng.random(px.shape[:-1]) < setup.detect_prob)
    px[~seen] = np.nan
    keep = (seen.sum(axis=2) >= min_cams).all(axis=1)
    keep[np.flatnonzero(keep)[n:]] = False
    return Poses(px[keep], length_mm, xyz[keep])


def triangulate(obs_px: np.ndarray, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    """(M, 3) positions of ``obs_px`` (M, C, 2) with NaN where a camera did not see the point."""
    from openptv2.orientation import point_positions

    flat = np.full(obs_px.shape, COORD_UNUSED)
    for c in range(len(cals)):
        seen = np.isfinite(obs_px[:, c, 0])
        if seen.any():
            flat[seen, c] = pixels_to_flat(obs_px[seen, c], cals[c], cpar)
    return np.asarray(point_positions(flat, cpar, cals, vpar, method="lsq")[0], float)


@dataclass
class Result:
    n: int  # poses used
    length_mm: float
    mean_error: float  # mean relative length error
    scatter: float  # RMS of the single-pose relative errors about their mean
    across: float  # scale across the viewing axis, minus one (intercept of e against u_z^2)
    across_se: float
    along: float  # scale along it, minus one (intercept + slope)
    along_se: float

    @property
    def sigmas(self) -> float:
        """The larger of the two scale errors in standard errors."""
        return max(abs(self.across) / max(self.across_se, 1e-12), abs(self.along) / max(self.along_se, 1e-12))

    def text(self) -> str:
        verdict = "the cameras are wrong" if self.sigmas > 3 else "no length error beyond the noise"
        return (f"{self.n} poses of {self.length_mm:g} mm: mean length error {100 * self.mean_error:+.2f} %, single pose "
                f"{100 * self.scatter:.1f} %; scale across the viewing axis {100 * self.across:+.2f} +- {100 * self.across_se:.2f} %, "
                f"along it {100 * self.along:+.2f} +- {100 * self.along_se:.2f} % ({self.sigmas:.1f} standard errors: {verdict}).")


def analyse(poses: Any, cals: list, cpar: Any, vpar: Any) -> Result:
    """Triangulate the dumbbell with ``cals`` and fit the relative length error against ``u_z^2``. ``poses`` is a
    :class:`Poses` or a ``selfcal.Dumbbell`` (same ``obs_px`` and ``length_mm``)."""
    obs = np.asarray(poses.obs_px, float)
    k = len(obs)
    xyz = triangulate(obs.reshape(k * 2, obs.shape[2], 2), cals, cpar, vpar).reshape(k, 2, 3)
    d = xyz[:, 1] - xyz[:, 0]
    length = np.linalg.norm(d, axis=1)
    ok = np.isfinite(length) & (length > 0)
    d, length = d[ok], length[ok]
    e = length / poses.length_mm - 1.0
    uz2 = (d[:, 2] / length) ** 2
    a = np.column_stack([np.ones(len(e)), uz2])
    coef, *_ = np.linalg.lstsq(a, e, rcond=None)
    resid = e - a @ coef
    cov = np.linalg.inv(a.T @ a) * (resid @ resid) / max(len(e) - 2, 1)
    along_var = cov[0, 0] + cov[1, 1] + 2 * cov[0, 1]
    return Result(int(ok.sum()), float(poses.length_mm), float(e.mean()), float(np.std(e)), float(coef[0]),
                  float(np.sqrt(cov[0, 0])), float(coef[0] + coef[1]), float(np.sqrt(max(along_var, 0.0))))


def sensitivity(setup: Any, length_mm: float = 20.0, n: int = 300, seed: int = 0) -> list:
    """(name, Result) of the dumbbell seen with the model cameras of ``setup`` for each error kind of the benchmark
    (and for a wrong fluid index): what the check can and cannot see."""
    from openptv2.vsc import benchmark as bench

    base = setup.rig
    cases: list[tuple[str, Any]] = [("none (exact cameras)", base)]
    for kind, size in (("drift", 0.5), ("wedge", 0.5), ("warp", 0.3), ("cylinder", 0.3), ("cylinder", 0.9)):
        case = bench.make_case(setup, kind, size)
        cases.append((f"{kind} {size:g} px", case.truth))
    for rel in (0.01, 0.02):
        cases.append((f"fluid index +{100 * rel:.0f} %", base.with_(n_water=base.n_water * (1 + rel))))
    out = []
    for name, truth in cases:
        poses = make_poses(setup, truth, length_mm, n, seed)
        out.append((name, analyse(poses, base.cals, setup.rig.cpar, setup.vpar)))
    return out


def table(rows: list) -> str:
    lines = ["| cameras | scale across the viewing axis | along it | single pose | different from 1 |", "|---|---|---|---|---|"]
    for name, r in rows:
        lines.append(f"| {name} | {100 * r.across:+.2f} +- {100 * r.across_se:.2f} % | {100 * r.along:+.2f} +- {100 * r.along_se:.2f} % | "
                     f"{100 * r.scatter:.1f} % | {'yes' if r.sigmas > 3 else 'no'} ({r.sigmas:.1f} sigma) |")
    return "\n".join(lines)


def check_recording(yaml_file: str, length_mm: float, cameras: str | None = None) -> str:
    """The table of :func:`analyse` for a real dumbbell recording, with its own cameras and (``cameras``: a folder of
    ``.ori``/``.addpar`` files named as in the experiment, e.g. the output of ``vsc.run``) with others."""
    from pathlib import Path

    from openptv2.algorithms.calibration import Calibration
    from openptv2.autocalibration import cam_files
    from openptv2.recorrespond import stored_frames
    from openptv2.selfcal import dumbbell_from_store
    from openptv2.vsc.heldout import load

    s = load(yaml_file)
    frames = stored_frames(s.store, len(s.cals)) or [int(f) for f in s.store.frames()]
    poses = dumbbell_from_store(s.store, len(s.cals), length_mm, first=min(frames), last=max(frames))
    rows = [("cameras of the parameter file", analyse(poses, s.cals, s.cpar, s.vpar))]
    if cameras:
        folder, base = Path(cameras), Path(yaml_file).resolve().parent
        other = []
        for c in range(len(s.cals)):
            _img, ori, addpar = cam_files(base, c)
            other.append(Calibration.from_file(str(folder / ori.name), str(folder / addpar.name)))
        rows.append((f"cameras in {folder}", analyse(poses, other, s.cpar, s.vpar)))
    return f"{len(poses.obs_px)} dumbbell frames, length {length_mm:g} mm\n\n" + table(rows)


def main(argv: list[str] | None = None) -> None:
    from openptv2.vsc import benchmark as bench

    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--recording", help="parameter file of a real dumbbell recording")
    parser.add_argument("--cameras", help="folder of other camera files to compare (e.g. the --out of vsc.run)")
    parser.add_argument("--experiment")
    parser.add_argument("--box", type=float, nargs=6)
    parser.add_argument("--length", type=float, default=20.0, help="dumbbell length [mm]")
    parser.add_argument("--poses", type=int, default=300)
    parser.add_argument("--noise", type=float, default=0.15, help="centroid noise [px]")
    args = parser.parse_args(argv)
    if args.recording:
        with contextlib.redirect_stdout(io.StringIO()):
            text = check_recording(args.recording, args.length, args.cameras)
        print(text)
        return
    with contextlib.redirect_stdout(io.StringIO()):
        setup = (bench.experiment_setup(args.experiment, np.array(args.box), noise_px=args.noise) if args.experiment
                 else bench.cavity_setup(noise_px=args.noise))
    print(f"Dumbbell of {args.length:g} mm, {args.poses} poses, centroid noise {args.noise} px, rig {setup.name}\n")
    print(table(sensitivity(setup, args.length, args.poses)))


if __name__ == "__main__":
    main()
