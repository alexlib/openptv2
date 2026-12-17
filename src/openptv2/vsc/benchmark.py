"""Truth benchmark for volume self-calibration: a rig whose imaging is known, a calibration that is
wrong by a chosen number of pixels, and scores of what a method recovers.

    uv run python -m openptv2.vsc.benchmark                          # the in-repo cavity-like rig
    uv run python -m openptv2.vsc.benchmark --experiment <yaml> --box -12 60 -11 65 -20 20

The truth is :class:`openptv2.synthetic_rig.TruthRig`, an imaging model computed independently of the
calibration code. The size of a calibration error is its **disparity**: the RMS reprojection residual,
in pixels, when exact observations of points in the volume are triangulated with the wrong cameras.
A global shift, rotation or stretch of all cameras together leaves it unchanged, which is why the 3D
errors are reported separately (as measured, and after the best affine map: the shape of the volume).

Error kinds:

- ``drift``: every camera's position, angles and principal point moved (a camera-parameter error);
- ``wedge``: the window's two faces are not parallel (no camera parameter represents it exactly);
- ``warp``: a smooth image distortion with no counterpart in the camera model (a bent window).

Not simulated: overlapping (merged) blobs, pixel locking, particle shape.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.calibration_consistency import self_calibrate_from_store
from openptv2.correspondences import match_correspondences_batch_parallel
from openptv2.loco import pixels_to_flat
from openptv2.orientation import point_positions
from openptv2.storage import RunStore
from openptv2.synthetic_rig import TruthRig, cavity_rig, score_matching

#: kind -> the error sizes (disparity RMS, px) of the standard benchmark
CASES = {"drift": (0.5, 1.0, 2.0, 5.0), "wedge": (0.5, 1.0), "warp": (0.3,)}


@dataclass
class WarpedRig(TruthRig):
    """A truth rig whose images carry a smooth distortion the camera model does not have:
    per camera, a sum of low-frequency waves over the sensor, ``warp_px`` in size."""

    warp_px: float = 0.0
    warp_seed: int = 0

    def project_cam(self, c: int, pts: np.ndarray) -> np.ndarray:
        px = super().project_cam(c, pts)
        if not self.warp_px:
            return px
        rng = np.random.default_rng((self.warp_seed, c))
        uv = px / np.array([self.cpar.imx, self.cpar.imy])
        shift = np.zeros_like(px)
        for axis in range(2):
            for _ in range(3):
                k = rng.uniform(0.7, 1.8, 2) * rng.choice((-1.0, 1.0), 2) * np.pi
                shift[:, axis] += np.sin(uv @ k + rng.uniform(0, 2 * np.pi))
        return np.asarray(px + self.warp_px * shift / np.sqrt(1.5))  # three waves: RMS about warp_px per axis


def _cylinder_hit(origin: np.ndarray, u: np.ndarray, axis_point: np.ndarray, axis: np.ndarray, radius: float) -> tuple:
    """Where rays (origin, u) first meet a cylinder of ``radius`` about the line (axis_point, axis), seen from
    outside, and the outward unit normal there. NaN where a ray misses."""
    q = origin - axis_point
    qp = q - np.sum(q * axis, axis=1, keepdims=True) * axis
    up = u - np.sum(u * axis, axis=1, keepdims=True) * axis
    a = np.sum(up * up, axis=1)
    b = np.sum(qp * up, axis=1)
    c = np.sum(qp * qp, axis=1) - radius**2
    disc = b * b - a * c
    t = (-b - np.sqrt(np.where(disc >= 0, disc, np.nan))) / a
    hit = origin + t[:, None] * u
    h = hit - axis_point
    normal = h - np.sum(h * axis, axis=1, keepdims=True) * axis
    return hit, normal / np.linalg.norm(normal, axis=1, keepdims=True)


@dataclass
class CurvedRig(TruthRig):
    """A truth rig whose window is a cylinder (axis along world z, or y where the window is perpendicular to z) instead of a plane: curvature
    ``curvature`` [1/mm] of the water-side surface, the glass thickness the same everywhere. Each camera's
    cylinder touches its flat window at the point nearest ``centre`` (the middle of the measured volume), so the
    flat model is right there and wrong by the sag away from it, mostly across the curvature, little along the
    axis (a one-dimensional lens)."""

    curvature: float = 0.0
    centre: tuple = (0.0, 0.0, 0.0)

    def _surfaces(self, c: int) -> tuple:
        cal = self.cals[c]
        gvec = np.asarray(cal.get_glass_vec(), float)
        s_front = float(np.linalg.norm(gvec))
        ghat = gvec / s_front
        # the cylinder axis: world z, unless the window is nearly perpendicular to it (the cavity rig), then world y
        z = np.array([0.0, 0.0, 1.0]) if abs(ghat[2]) < 0.7 else np.array([0.0, 1.0, 0.0])
        axis = z - (z @ ghat) * ghat
        axis /= np.linalg.norm(axis)
        radius = 1.0 / self.curvature
        tangent = np.asarray(self.centre, float) + (s_front - ghat @ np.asarray(self.centre, float)) * ghat
        return tangent - radius * ghat, axis, radius  # a point on the axis, its direction, the water-side radius

    def project_cam(self, c: int, pts: np.ndarray) -> np.ndarray:
        if not self.curvature:
            return super().project_cam(c, pts)
        from openptv2.algorithms.imgcoord import img_coord_batch
        from openptv2.synthetic_rig import _refract, _unit

        cal = self.cals[c]
        pts = np.asarray(pts, float).reshape(-1, 3)
        cam = np.broadcast_to(np.asarray(cal.get_pos(), float), pts.shape)
        a_point, axis, r_in = self._surfaces(c)
        r_out = r_in + self.glass_thickness

        def miss(u: np.ndarray) -> np.ndarray:
            pa, na = _cylinder_hit(cam, u, a_point, axis, r_out)
            ug = _refract(u, na, self.n_air / self.n_glass)
            pb, nb = _cylinder_hit(pa, ug, a_point, axis, r_in)
            uw = _refract(ug, nb, self.n_glass / self.n_water)
            d = pts - pb
            return np.asarray(d - np.sum(d * uw, axis=1, keepdims=True) * uw)

        u0 = _unit(pts - cam)
        a = np.where(np.abs(u0[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        e1 = _unit(np.cross(u0, a))
        e2 = np.cross(u0, e1)
        x = np.zeros((len(pts), 2))
        h = 1e-7

        def direction(x: np.ndarray) -> np.ndarray:
            return np.asarray(_unit(u0 + x[:, :1] * e1 + x[:, 1:] * e2))

        for _ in range(14):  # Gauss-Newton on the perpendicular miss, as synthetic_rig.air_direction
            r = miss(direction(x))
            j0 = (miss(direction(x + np.array([h, 0]))) - r) / h
            j1 = (miss(direction(x + np.array([0, h]))) - r) / h
            a11, a12, a22 = np.sum(j0 * j0, 1), np.sum(j0 * j1, 1), np.sum(j1 * j1, 1)
            b1, b2 = -np.sum(j0 * r, 1), -np.sum(j1 * r, 1)
            det = a11 * a22 - a12**2
            step = np.stack([(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det], axis=1)
            x = x + np.where(np.isfinite(step), step, 0.0)
        u = direction(x)
        eff = cam + u * np.linalg.norm(pts - cam, axis=1, keepdims=True)
        m = np.asarray(img_coord_batch(np.ascontiguousarray(eff), cal, self._vacuum()), float)
        cp = self.cpar
        return np.column_stack([m[:, 0] / cp.pix_x + cp.imx / 2, cp.imy / 2 - m[:, 1] / cp.pix_y])


@dataclass
class Setup:
    """The rig, the measured volume and the recording to imitate."""

    rig: TruthRig
    vpar: Any
    box: np.ndarray  # (3, 2): low and high of x, y, z [mm]
    particles: int = 900
    noise_px: float = 0.15
    detect_prob: float = 0.88
    spurious: float = 0.05  # extra blobs that belong to no particle, as a share of the particles
    frames: int = 8
    step_mm: float = 0.0  # typical step per frame; 0: new random particles every frame
    name: str = "rig"


def cavity_setup(**kw: Any) -> Setup:
    rig = cavity_rig()
    return Setup(rig, rig.vpar, np.array([[-30.0, 30.0]] * 3), name="cavity-like rig", **kw)


def experiment_setup(yaml_file: str | Path, box: np.ndarray, **kw: Any) -> Setup:
    """The truth rig built from an experiment's calibration (read only), imitating its recording."""
    from openptv2.recorrespond import load_parameters

    cpar, vpar, cals, _ = load_parameters(Path(yaml_file))
    rig = TruthRig.from_cals(cals, cpar)
    rig.cpar, rig.vpar = cpar, vpar
    return Setup(rig, vpar, np.asarray(box, float).reshape(3, 2), name=Path(yaml_file).parent.name, **kw)


def volume_points(setup: Setup, n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(setup.box[:, 0], setup.box[:, 1], (n, 3))


def triangulate(px: np.ndarray, cals: list, cpar: Any, vpar: Any) -> np.ndarray:
    flat = np.stack([pixels_to_flat(px[:, c], cals[c], cpar) for c in range(len(cals))], axis=1)
    return np.asarray(point_positions(flat, cpar, cals, vpar, method="lsq")[0], float)


@dataclass
class Geometry:
    disparity_px: float  # RMS reprojection residual of exact observations
    err3d_um: float  # RMS 3D error as measured
    shape_um: float  # RMS 3D error after the best affine map
    nonrigid_um: float = 0.0  # ... after the best shift and rotation
    nonsimilar_um: float = 0.0  # ... after the best shift, rotation and uniform scale
    scale: float = 1.0  # uniform scale of the measured volume against the truth


def geometry(truth: TruthRig, cals: list, setup: Setup, n: int = 3000) -> Geometry:
    """How wrong the cameras ``cals`` are, from exact observations of the truth (no noise)."""
    pts = volume_points(setup, n, seed=123)
    px = truth.project(pts)
    ok = np.isfinite(px).all(axis=(1, 2))
    pts, px = pts[ok], px[ok]
    cpar = setup.rig.cpar
    found = triangulate(px, cals, cpar, setup.vpar)
    exact = TruthRig.from_cals(cals, cpar)
    exact.cpar = cpar
    back = np.stack([exact.project_cam(c, found) for c in range(len(cals))], axis=1)
    disparity = float(np.sqrt(np.nanmean(np.sum((back - px) ** 2, axis=2))))
    from openptv2.vsc.frame import frame_error

    split = frame_error(found, pts)
    return Geometry(disparity, split.total, split.after_affine, split.after_rigid, split.after_similarity, split.scale)


@dataclass
class Case:
    kind: str
    target_px: float
    truth: TruthRig
    model: list  # the (wrong) calibration a method starts from


def _drifted(cals: list, scale: float, seed: int) -> list:
    rng = np.random.default_rng(seed)
    out = [copy.deepcopy(c) for c in cals]
    for cal in out:
        cal.set_pos(cal.get_pos() + rng.normal(0, 0.15, 3) * scale)
        cal.set_angles(cal.get_angles() + rng.normal(0, 2e-4, 3) * scale)
        cal.int_par.xh += rng.normal(0, 0.003) * scale
        cal.int_par.yh += rng.normal(0, 0.003) * scale
        cal.invalidate_mmlut()
    return out


def _case_at(setup: Setup, kind: str, scale: float, seed: int) -> tuple[TruthRig, list]:
    nominal = [copy.deepcopy(c) for c in setup.rig.cals]
    if kind == "drift":
        return setup.rig, _drifted(nominal, scale, seed)
    if kind == "wedge":
        rng = np.random.default_rng(seed)
        tilts = [tuple(rng.normal(0, 1e-3, 2) * scale) for _ in nominal]
        return setup.rig.with_(tilt_front=tilts), nominal
    if kind == "warp":
        base = setup.rig
        warped = WarpedRig(**{k: getattr(base, k) for k in TruthRig.__dataclass_fields__}, warp_px=scale, warp_seed=seed)
        return warped, nominal
    if kind == "cylinder":
        base = setup.rig
        curved = CurvedRig(**{k: getattr(base, k) for k in TruthRig.__dataclass_fields__}, curvature=scale * 1e-3,
                           centre=tuple(setup.box.mean(axis=1)))
        return curved, nominal
    raise ValueError(f"unknown error kind {kind!r}")


def make_case(setup: Setup, kind: str, target_px: float, seed: int = 3) -> Case:
    """A case of ``kind`` whose disparity is ``target_px`` (found by bisection on the size of the error)."""
    low, high = 0.0, 1.0
    for _ in range(40):
        if geometry(*_case_at(setup, kind, high, seed), setup, n=300).disparity_px >= target_px:
            break
        high *= 2.0
    else:
        raise ValueError(f"{kind}: cannot reach {target_px} px")
    for _ in range(18):
        mid = 0.5 * (low + high)
        if geometry(*_case_at(setup, kind, mid, seed), setup, n=300).disparity_px < target_px:
            low = mid
        else:
            high = mid
    truth, model = _case_at(setup, kind, high, seed)
    return Case(kind, target_px, truth, model)


def flow(setup: Setup, seed: int) -> Any:
    """A smooth steady velocity field over the box (a few random Fourier modes, divergence-free in
    x-y), scaled so that the RMS step is ``setup.step_mm`` per frame."""
    rng = np.random.default_rng(seed)
    size = np.ptp(setup.box, axis=1)
    modes = [(rng.normal(0, 1, 3) * 2 * np.pi / size, rng.uniform(0, 2 * np.pi), rng.normal(0, 1, 3)) for _ in range(4)]

    def velocity(x: np.ndarray) -> np.ndarray:
        v = np.zeros_like(x)
        for k, phase, amp in modes:
            s_ = np.sin(x @ k + phase)[:, None]
            v += s_ * np.cross(k, amp)[None, :]  # k . v = 0 for each mode: divergence-free
        return v

    probe = volume_points(setup, 2000, seed=seed)
    norm = np.sqrt(np.mean(np.sum(velocity(probe) ** 2, axis=1)))
    return lambda x: velocity(x) * setup.step_mm / max(norm, 1e-12)


def trajectories(setup: Setup, seed: int) -> list:
    """Positions per frame of particles moved by :func:`flow`; a particle that leaves the box comes
    back as a new one (new index) at a random place."""
    rng = np.random.default_rng(seed)
    move = flow(setup, seed)
    pts = volume_points(setup, setup.particles, seed=seed)
    ids = np.arange(setup.particles)
    next_id = setup.particles
    out = []
    for _ in range(setup.frames):
        out.append((ids.copy(), pts.copy()))
        pts = pts + move(pts)
        gone = ~((pts >= setup.box[:, 0]) & (pts <= setup.box[:, 1])).all(axis=1)
        pts[gone] = rng.uniform(setup.box[:, 0], setup.box[:, 1], (int(gone.sum()), 3))
        ids[gone] = np.arange(next_id, next_id + int(gone.sum()))
        next_id += int(gone.sum())
    return out


def vibration(frames: int, n_cams: int, camera: int, amplitude_px: float, period_frames: float,
              jitter_px: float = 0.0, seed: int = 0) -> np.ndarray:
    """Image shifts (frames, n_cams, 2) [px] of one vibrating camera: a sine of ``amplitude_px`` and
    ``period_frames`` along a random direction, plus white jitter of ``jitter_px`` RMS per axis."""
    rng = np.random.default_rng(seed)
    shifts = np.zeros((frames, n_cams, 2))
    direction = rng.normal(0, 1, 2)
    direction /= np.linalg.norm(direction)
    t = np.arange(frames)
    shifts[:, camera] = (amplitude_px * np.sin(2 * np.pi * t / period_frames + rng.uniform(0, 2 * np.pi)))[:, None] * direction
    shifts[:, camera] += rng.normal(0, jitter_px, (frames, 2))
    return shifts


def record(setup: Setup, truth: TruthRig, path: Path, seed: int = 1, image_shift: np.ndarray | None = None) -> dict:
    """A run store of noisy blobs seen by ``truth``; returns ``{frame: true positions}`` (indexed by
    particle). A blob's target number is its particle's index (negative: a spurious blob)."""
    rng = np.random.default_rng(seed)
    store = RunStore(str(path), mode="a")
    positions = {}
    moving = trajectories(setup, seed) if setup.step_mm > 0 else None
    for frame in range(1, setup.frames + 1):
        if moving is not None:
            ids, pts_now = moving[frame - 1]
            pts = np.full((int(ids.max()) + 1, 3), np.nan)
            pts[ids] = pts_now
        else:
            pts = volume_points(setup, setup.particles, seed=1000 * seed + frame)
        px = np.full((len(pts), len(truth.cals), 2), np.nan)
        alive = np.isfinite(pts[:, 0])
        px[alive] = truth.observe(pts[alive], setup.noise_px, rng)
        if image_shift is not None:  # a camera (or the window in front of it) moved in this frame
            px = px + image_shift[frame - 1][None, :, :]
        seen = np.isfinite(px[:, :, 0]) & (rng.random((len(pts), len(truth.cals))) < setup.detect_prob)
        for c in range(len(truth.cals)):
            rows = np.flatnonzero(seen[:, c])
            extra = int(setup.spurious * setup.particles)
            targets = np.zeros((len(rows) + extra, 8))
            targets[: len(rows), 0] = rows
            targets[len(rows):, 0] = -1 - (np.arange(extra) + c * extra)
            targets[: len(rows), 1:3] = px[rows, c]
            targets[len(rows):, 1:3] = rng.uniform(0, [truth.cpar.imx, truth.cpar.imy], (extra, 2))
            targets[:, 3:] = (9, 3, 3, 400, -1)
            store.write_targets(c, frame, targets[np.argsort(targets[:, 2], kind="stable")])
        positions[frame] = pts
    return positions


def match(setup: Setup, cals: list, path: Path, positions: dict) -> dict:
    """Match the blobs of ``path`` with ``cals`` (stored); the truth-based scores."""
    frames = list(positions)
    match_correspondences_batch_parallel(frames=frames, cpar=setup.rig.cpar, cals=list(cals), vpar=setup.vpar,
                                         zarr_store_path=str(path), n_workers=1, write_to_store=True)
    return score_matching(RunStore(str(path), mode="r"), frames, positions, n_cams=len(cals))


@dataclass
class Score:
    method: str
    geometry: Geometry
    recall: float  # share of the particles seen by all cameras that are matched right
    ghosts: float  # share of the 4-camera matches that are wrong
    seconds: float = 0.0
    note: str = ""
    cals: list = field(default_factory=list, repr=False)


def baseline(setup: Setup, cals: list, path: Path, positions: dict, rounds: int, forced: bool) -> tuple[list, str]:
    """openptv2's tracer self-calibration as it is today: match, fit, up to ``rounds`` times. ``forced``:
    take the new cameras even when its own acceptance test declines them (what the fit can do at best)."""
    taken, note = 0, ""
    for _ in range(rounds):
        match(setup, cals, path, positions)
        result = self_calibrate_from_store(RunStore(str(path), mode="r"), list(positions), cals, setup.rig.cpar,
                                           setup.vpar, max_nfev=120)
        if not (result.accepted or forced):
            note = result.message
            break
        if result.n_fit == 0:  # nothing to fit on: matching found too little
            note = result.message
            break
        cals, taken = result.cals, taken + 1
    return cals, f"{taken} update(s)" + (f"; stopped: {note[:70]}" if note else "")


def fixed_points(setup: Setup, cals: list, path: Path, positions: dict, rounds: int = 3) -> tuple[list, str]:
    """Correction A: match, then fit each camera to fixed triangulated points (``vsc.correct``), repeated."""
    from openptv2.calibration_consistency import collect_clean_points
    from openptv2.vsc.correct import correct_with_fixed_points

    notes = []
    for _ in range(rounds):
        match(setup, cals, path, positions)
        clean = collect_clean_points(RunStore(str(path), mode="r"), list(positions), len(cals))
        if len(clean["centre"]) < 100:
            notes.append(f"only {len(clean['centre'])} clean points")
            break
        result = correct_with_fixed_points(cals, setup.rig.cpar, setup.vpar, clean["centre"])
        cals = result.cals
        notes.append(f"{result.rounds[0]:.3f}->{result.rounds[-1]:.3f} px")
    return cals, "; ".join(notes)


def evaluate(setup: Setup, case: Case, folder: Path, methods: dict) -> list[Score]:
    """Score the starting cameras and every method (name -> ``f(setup, cals, path, positions) -> (cals, note)``)."""
    path = folder / f"{case.kind}_{case.target_px:g}.zarr"
    positions = record(setup, case.truth, path)
    scores = []
    for name, method in {"start": None, **methods}.items():
        began = time.perf_counter()
        cals, note = (case.model, "") if method is None else method(setup, case.model, path, positions)
        seconds = time.perf_counter() - began
        found = match(setup, cals, path, positions)
        scores.append(Score(name, geometry(case.truth, cals, setup), found["recall"], found["ghost_share"],
                            seconds, note, cals))
    return scores


BASELINES = {
    "selfcal": lambda s, c, p, t: baseline(s, c, p, t, rounds=3, forced=False),
    "selfcal forced": lambda s, c, p, t: baseline(s, c, p, t, rounds=3, forced=True),
    "fixed points": fixed_points,
}


def table(setup: Setup, results: list) -> str:
    lines = [
        f"## {setup.name}", "",
        f"{setup.particles} particles per frame, {setup.frames} frames, centre noise {setup.noise_px} px, "
        f"detection probability {setup.detect_prob}, {100 * setup.spurious:g} % spurious blobs.", "",
        "| error | method | disparity px | 3D error um | without shift+rotation | without scale too | shape (non-linear) | scale - 1 | right matches | ghost share | time s | note |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case, scores in results:
        for s in scores:
            g = s.geometry
            lines.append(f"| {case.kind} {case.target_px:g} px | {s.method} | {g.disparity_px:.3f} | {g.err3d_um:.1f} | "
                         f"{g.nonrigid_um:.1f} | {g.nonsimilar_um:.1f} | {g.shape_um:.1f} | {1e6 * (g.scale - 1):+.0f}e-6 | "
                         f"{100 * s.recall:.1f} % | {100 * s.ghosts:.1f} % | {s.seconds:.0f} | {s.note} |")
    return "\n".join(lines)


def run(setup: Setup, cases: dict | None = None, methods: dict | None = None, progress: bool = False) -> str:
    results = []
    with tempfile.TemporaryDirectory() as folder:
        exact = Case("none", 0.0, setup.rig, [copy.deepcopy(c) for c in setup.rig.cals])
        wanted = [(k, size) for k, sizes in (cases or CASES).items() for size in sizes]
        todo: list[Case | tuple[str, float]] = [exact, *wanted]
        for item in todo:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                case = item if isinstance(item, Case) else make_case(setup, item[0], item[1])
                chosen = {} if case.kind == "none" else (BASELINES if methods is None else methods)
                results.append((case, evaluate(setup, case, Path(folder), chosen)))
            if progress:
                print(table(setup, results[-1:]).split("|---|\n")[-1], flush=True)
    return table(setup, results)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment", help="parameter file whose calibration and volume to imitate")
    parser.add_argument("--box", type=float, nargs=6, help="measured volume: xmin xmax ymin ymax zmin zmax [mm]")
    parser.add_argument("--particles", type=int)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--out", help="write the table to this file")
    args = parser.parse_args(argv)
    extra: dict[str, Any] = {"frames": args.frames, "noise_px": args.noise}
    if args.particles:
        extra["particles"] = args.particles
    if args.experiment:
        if not args.box:
            parser.error("--experiment needs --box")
        setup = experiment_setup(args.experiment, np.array(args.box), **extra)
    else:
        setup = cavity_setup(**extra)
    text = run(setup, progress=True)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
