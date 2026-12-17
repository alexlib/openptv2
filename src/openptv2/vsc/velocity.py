"""What does a 3D error do to the velocity? (docs/plans/2026-12-06-vsc-plan-small-changes.md, "Next")

Particles move through a known smooth flow (``vsc.benchmark.trajectories``). Their true positions in two
consecutive frames give the true velocity; the same particles observed through the true cameras and
triangulated with the *wrong* cameras give the measured one (the particles' identities are known, so
no tracking error mixes in). The velocity error is split as in Ling et al. 2026 into a systematic and
a random part, all normalised by the largest true velocity. A flow with no mean velocity has no
"bias" in the sense of a mean offset (a scale error cancels in the mean), so the systematic part is
the linear map between the true and the measured velocity, v_meas = a + G v_true:

    offset  a,                                (a shift of the volume or a uniform velocity error)
    gain    G - I: its isotropic part (a scale error scales every velocity by the same fraction)
            and the rest (stretch, shear, rotation of the velocity vectors),
    residual the part that no linear map explains (a deformation that varies with position, and noise).

The gradient quantities are local, from a linear fit of the velocity over the 24 nearest particles:
strain rate, vorticity and the change of the divergence (the flow is incompressible, so it measures a volume change).

    uv run python -m openptv2.vsc.velocity --experiment <parameters.yaml> --box xmin xmax ymin ymax zmin zmax
"""

from __future__ import annotations

import argparse
import contextlib
import io
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from openptv2.vsc import benchmark as bench


@dataclass
class VelocityError:
    offset: np.ndarray  # (3,) mean error, of the largest true velocity
    gain: np.ndarray  # (3, 3) G - I of v_meas = a + G v_true
    residual: float  # RMS of what the linear map leaves (all components), of the largest true velocity
    rms: float  # RMS of the whole error (all components)
    strain: float  # relative error of the local strain rate
    vorticity: float  # relative error of the local vorticity
    divergence: float  # RMS change of the divergence by the error (a volume change), relative to the RMS true gradient
    n: int = 0

    @property
    def isotropic(self) -> float:
        return float(np.trace(self.gain) / 3)

    @property
    def anisotropic(self) -> float:
        return float(np.linalg.norm(self.gain - self.isotropic * np.eye(3)))

    def row(self) -> str:
        return (f"{100 * np.abs(self.offset).max():.2f} | {100 * self.isotropic:+.2f} | {100 * self.anisotropic:.2f} | "
                f"{100 * self.residual:.2f} | {100 * self.strain:.1f} % | {100 * self.vorticity:.1f} % | "
                f"{100 * self.divergence:.1f} %")


def local_gradients(x: np.ndarray, v: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """(N, 3, 3) velocity gradient ``dv_i/dx_j`` at every particle from a linear fit over its neighbours."""
    dx = x[neighbours] - x[:, None, :]
    design = np.concatenate([dx, np.ones((*dx.shape[:2], 1))], axis=2)  # (N, k, 4)
    coef = np.linalg.pinv(design) @ v[neighbours]  # (N, 4, 3)
    return np.asarray(np.transpose(coef[:, :3, :], (0, 2, 1)))


def velocity_error(true0: np.ndarray, true1: np.ndarray, meas0: np.ndarray, meas1: np.ndarray,
                   k: int = 24) -> VelocityError:
    """Compare the velocities measured from ``meas0 -> meas1`` with the true ``true0 -> true1`` of the
    same particles (rows correspond)."""
    v_true, v_meas = true1 - true0, meas1 - meas0
    umax = float(np.max(np.linalg.norm(v_true, axis=1)))
    design = np.c_[v_true, np.ones(len(v_true))]
    coef = np.linalg.lstsq(design, v_meas, rcond=None)[0]  # (4, 3): G^T above, a below
    gain = coef[:3].T - np.eye(3)
    err = (v_meas - v_true) / umax
    left = (v_meas - design @ coef) / umax
    mid_true, mid_meas = 0.5 * (true0 + true1), 0.5 * (meas0 + meas1)
    neighbours = cKDTree(mid_true).query(mid_true, k=k + 1)[1]
    a_true = local_gradients(mid_true, v_true, neighbours)
    a_meas = local_gradients(mid_meas, v_meas, neighbours)

    def sym(a: np.ndarray) -> np.ndarray:
        return np.asarray(0.5 * (a + np.transpose(a, (0, 2, 1))))

    def rel(diff: np.ndarray, ref: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=(1, 2))) / np.mean(np.sum(ref ** 2, axis=(1, 2)))))

    s_t, s_m = sym(a_true), sym(a_meas)
    w_t, w_m = a_true - s_t, a_meas - sym(a_meas)
    div = np.trace(a_meas - a_true, axis1=1, axis2=2)  # the true flow's own estimate removed: it is not exactly zero
    return VelocityError(coef[3] / umax, gain, float(np.sqrt(np.mean(left ** 2))), float(np.sqrt(np.mean(err ** 2))),
                         rel(s_m - s_t, s_t), rel(w_m - w_t, w_t),
                         float(np.sqrt(np.mean(div ** 2) / np.mean(np.sum(a_true ** 2, axis=(1, 2))))), len(v_true))


def particle_pairs(setup: bench.Setup, seed: int = 7) -> list:
    """(true0, true1) of the particles present in both of two consecutive frames, for every pair."""
    moving = bench.trajectories(setup, seed)
    pairs = []
    for (ids0, p0), (ids1, p1) in zip(moving[:-1], moving[1:], strict=True):
        keep = ids0 == ids1
        pairs.append((p0[keep], p1[keep]))
    return pairs


def through_cameras(setup: bench.Setup, truth: Any, cals: list, seed: int = 7,
                    noise_px: float | None = None) -> Callable[[np.ndarray, np.ndarray], tuple]:
    """A measuring function: true positions -> positions triangulated with ``cals`` from blobs that
    ``truth`` produced, with ``noise_px`` of centroid noise (default: the setup's; 0 shows the systematic
    part alone). Particles that leave an image in either frame are dropped from both."""
    rng = np.random.default_rng(seed)
    noise = setup.noise_px if noise_px is None else noise_px

    def measure(p0: np.ndarray, p1: np.ndarray) -> tuple:
        px0, px1 = truth.observe(p0, noise, rng), truth.observe(p1, noise, rng)
        ok = np.isfinite(px0).all(axis=(1, 2)) & np.isfinite(px1).all(axis=(1, 2))
        cpar = setup.rig.cpar
        return ok, bench.triangulate(px0[ok], cals, cpar, setup.vpar), bench.triangulate(px1[ok], cals, cpar, setup.vpar)

    return measure


def measure_velocity(setup: bench.Setup, pairs: list, measure: Callable) -> VelocityError:
    parts = []
    for p0, p1 in pairs:
        ok, m0, m1 = measure(p0, p1)
        parts.append(velocity_error(p0[ok], p1[ok], m0, m1))
    weights = np.array([p.n for p in parts], float)
    avg = lambda f: sum(w * f(p) for w, p in zip(weights, parts, strict=True)) / weights.sum()  # noqa: E731
    return VelocityError(avg(lambda p: p.offset), avg(lambda p: p.gain), float(avg(lambda p: p.residual)), float(avg(lambda p: p.rms)),
                         float(avg(lambda p: p.strain)), float(avg(lambda p: p.vorticity)), float(avg(lambda p: p.divergence)),
                         int(weights.sum()))


def transformations(box: np.ndarray, noise_mm: float, seed: int = 5) -> dict:
    """Pure changes of the 3D positions, the parts a camera error can consist of, each with the same
    position noise (``noise_mm`` per axis)."""
    centre, size = box.mean(axis=1), np.ptp(box, axis=1)
    rng = np.random.default_rng(seed)

    def about(f: Callable) -> Callable:
        return lambda p: f(p - centre) + centre

    def rotation(deg: float) -> Callable:
        a = np.radians(deg)
        r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        return about(lambda q: q @ r.T)

    wave = lambda p: 0.3 * np.sin(2 * np.pi * p[:, [1, 2, 0]] / size)  # noqa: E731  # 0.3 mm, one wave over the box
    out = {
        "none (position noise only)": lambda p: p,
        "shift 1 mm": lambda p: p + np.array([1.0, 0.5, -0.7]),
        "rotation 0.5 degree": rotation(0.5),
        "scale +1 %": about(lambda q: q * 1.01),
        "stretch x +1 %": about(lambda q: q * np.array([1.01, 1.0, 1.0])),
        "shear xy 1 %": about(lambda q: q + np.c_[0.01 * q[:, 1], np.zeros(len(q)), np.zeros(len(q))]),
        "non-linear, 0.3 mm over one box": lambda p: p + wave(p - centre),
    }
    return {name: (lambda p, f=f: f(p) + rng.normal(0, noise_mm, p.shape)) for name, f in out.items()}


def analytic(setup: bench.Setup, noise_mm: float, pairs: list) -> list:
    rows = []
    for name, f in transformations(setup.box, noise_mm).items():
        def measure(p0: np.ndarray, p1: np.ndarray, f: Callable = f) -> tuple:
            return np.ones(len(p0), bool), f(p0), f(p1)
        rows.append((name, measure_velocity(setup, pairs, measure)))
    return rows


def table(rows: list, first: str = "error") -> str:
    out = [f"| {first} | offset (% of max) | gain, isotropic % | gain, rest % | residual (% of max) | strain | vorticity | divergence |",
           "|---|---|---|---|---|---|---|---|"]
    out += [f"| {name} | {err.row()} |" for name, err in rows]
    return "\n".join(out)


def cameras_table(setup: bench.Setup, cases: dict, pairs: list) -> str:
    """Velocity errors of wrong cameras, as calibrated and after each correction method."""
    out = ["| error | method | 3D error um | after shift+rotation | after scale | scale - 1 | offset (% of max) | gain, isotropic % "
           "| gain, rest % | residual (% of max) | strain | vorticity | divergence |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    with tempfile.TemporaryDirectory() as folder:
        for kind, sizes in cases.items():
            for size in sizes:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    case = bench.make_case(setup, kind, size)
                    scores = bench.evaluate(setup, case, Path(folder), bench.BASELINES)
                    errors = [measure_velocity(setup, pairs, through_cameras(setup, case.truth, sc.cals, noise_px=0.0)) for sc in scores]
                for sc, err in zip(scores, errors, strict=True):
                    g = sc.geometry
                    out.append(f"| {kind} {size:g} px | {sc.method} | {g.err3d_um:.0f} | {g.nonrigid_um:.0f} | {g.nonsimilar_um:.0f} | "
                               f"{g.scale - 1:+.4f} | {err.row()} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--experiment")
    parser.add_argument("--box", type=float, nargs=6)
    parser.add_argument("--particles", type=int, default=1500)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--step", type=float, default=0.5, help="RMS displacement per frame [mm]")
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    kw: dict[str, Any] = dict(particles=args.particles, frames=args.frames, step_mm=args.step, noise_px=args.noise)
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.experiment, np.array(args.box), **kw) if args.experiment else bench.cavity_setup(**kw)
    pairs = particle_pairs(setup)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        floor = measure_velocity(setup, pairs, through_cameras(setup, setup.rig, setup.rig.cals))
        probe = through_cameras(setup, setup.rig, setup.rig.cals)(*pairs[0])
        noise_mm = float(np.sqrt(np.mean((probe[1] - pairs[0][0][probe[0]]) ** 2)))  # per axis, from the true cameras
        parts = [f"Position noise from the true cameras: {1e3 * noise_mm:.0f} um per axis; RMS step {args.step} mm per frame.", "",
                 "Pure changes of the 3D positions (no noise: the systematic part alone):", "", table(analytic(setup, 0.0, pairs)), "",
                 "Wrong cameras (velocity measured without noise), as calibrated ('start') and after each correction:", "",
                 cameras_table(setup, {"drift": (0.5, 1.0), "wedge": (0.5,), "warp": (0.3, 0.5)}, pairs), "",
                 "With the position noise of the true cameras and nothing else wrong (the floor under every row above):", "",
                 table([("true cameras, noise only", floor)])]
    text = "\n".join(parts)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
