"""When does the calibration block's weight in the joint fit help, and when not? A sweep with known truth.

Two situations a recording can be in:

A. *files wrong*: the block images show the cameras as they are during the recording, the camera files are off;
B. *moved*: the camera files are the calibration of the block images, and the cameras moved afterwards (the block
   images show where they *were*).

For each, block qualities from ideal to wrong and weights from 0.01 to 0.9. Reported: the 3D error against the truth of
the recording (total, and after a best shift and rotation, which is what velocities feel), the disparity that is left,
and what can be seen without truth (the block's reprojection before and after, the tracers' disparity after).

    uv run python -m openptv2.vsc.anchorshare <parameters.yaml> --box xmin xmax ymin ymax zmin zmax --out rows.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from openptv2.vsc import benchmark as bench
from openptv2.vsc.anchors import Anchors
from openptv2.vsc.correct import (
    correct_jointly,
    correct_with_fixed_points,
    fit_to_anchors,
)
from openptv2.vsc.design import planes
from openptv2.vsc.frame import _project, _triangulate
from openptv2.vsc.select import CANDIDATES

FREE = CANDIDATES["exterior + interior + lens"]
SHARES = (0.01, 0.05, 0.2, 0.5, 0.9)  # 0 is refused: the volume then floats away by millimetres
FAR, INSIDE = [-70.0, -55.0, -40.0, -25.0], [-20.0, -7.0, 7.0, 20.0]
#: name -> (z levels, points, plane-depth error mm, lighting bias px, share of wrong dots, shift of the known z mm)
BLOCKS = {
    "ideal": (FAR, 120, 0.0, 0.0, 0.0, 0.0),
    "realistic": (FAR, 120, 0.1, 0.25, 0.0, 0.0),
    "realistic, inside the volume": (INSIDE, 120, 0.1, 0.25, 0.0, 0.0),
    "16 points": (FAR, 16, 0.1, 0.25, 0.0, 0.0),
    "one plane": ([-47.0], 120, 0.1, 0.25, 0.0, 0.0),
    "10 % wrong dots": (FAR, 120, 0.1, 0.25, 0.1, 0.0),
    "known z wrong by 1 mm": (FAR, 120, 0.1, 0.25, 0.0, 1.0),
}
CASES = (("A", "none", 0.0), ("A", "drift", 0.5), ("A", "drift", 1.0), ("B", "drift", 0.5), ("B", "drift", 1.0),
         ("A", "wedge", 1.0), ("A", "warp", 0.3), ("A", "cylinder", 0.3), ("A", "cylinder", 0.9), ("A", "index", 0.01))


def make_block(setup: Any, rig: Any, name: str, seed: int, noise_px: float = 0.25) -> Anchors:
    z_levels, n, depth, bias, wrong, shift = BLOCKS[name]
    rng = np.random.default_rng(100 + seed)
    xyz = planes(setup.box, z_levels, n, 5 + seed)
    obs = rig.observe(xyz, noise_px, np.random.default_rng(5 + seed))
    keep = np.isfinite(obs[..., 0]).sum(axis=1) >= 3
    xyz, obs = xyz[keep].copy(), obs[keep].copy()
    plane = np.argmin(np.abs(xyz[:, 2:3] - np.array(z_levels)[None]), axis=1)
    for c in range(obs.shape[1]):
        k = rng.normal(0, 1, (3, 2)) / 40.0
        for ax in range(2):
            obs[:, c, ax] += bias * np.sqrt(2) * np.sin(xyz @ k[:, ax] + rng.uniform(0, 6.3))
    bad = rng.random(obs.shape[:2]) < wrong
    angle = rng.uniform(0, 2 * np.pi, obs.shape[:2])
    obs[bad] += 3.0 * np.stack([np.cos(angle), np.sin(angle)], axis=2)[bad]
    xyz[:, 2] += rng.normal(0, depth, len(z_levels))[plane] + shift
    return Anchors(xyz, obs)


def situation(setup: Any, which: str, kind: str, size: float, block: str, seed: int) -> tuple:
    """(truth during the recording, camera files, block)."""
    rig, cals, cpar = setup.rig, list(setup.rig.cals), setup.rig.cpar
    case = None
    if kind == "index":
        truth = rig.with_(n_water=rig.n_water * (1 + size))
    elif kind in ("wedge", "warp", "cylinder"):
        truth = bench.make_case(setup, kind, size, seed=3 + seed).truth
    else:
        truth = rig
        if kind == "drift":
            case = bench.make_case(setup, "drift", size, seed=3 + seed)
    if which == "B" and case is not None:
        anchors = make_block(setup, rig, block, seed)  # photographed before the cameras moved
        files = fit_to_anchors(cals, cpar, anchors.per_camera(), free=FREE)
        moved = [_moved(f, m, c) for f, m, c in zip(files, case.model, cals, strict=True)]
        return rig.with_(cals=case.model), files, anchors, moved
    anchors = make_block(setup, truth, block, seed)
    files = fit_to_anchors(cals, cpar, anchors.per_camera(), free=FREE)
    if case is not None:
        files = [_moved(f, m, c) for f, m, c in zip(files, case.model, cals, strict=True)]
    return truth, files, anchors, None


def _moved(file: Any, moved: Any, nominal: Any) -> Any:
    """``file`` with the change from ``nominal`` to ``moved`` applied (pose and principal point)."""
    import copy

    out = copy.deepcopy(file)
    out.set_pos(out.get_pos() + moved.get_pos() - nominal.get_pos())
    out.set_angles(out.get_angles() + moved.get_angles() - nominal.get_angles())
    out.int_par.xh += moved.int_par.xh - nominal.int_par.xh
    out.int_par.yh += moved.int_par.yh - nominal.int_par.yh
    out.invalidate_mmlut()
    return out


def seen_without_truth(cals: list, setup: Any, anchors: Anchors, tracers: np.ndarray) -> tuple:
    """(median block reprojection [px], median tracer miss [px])."""
    cpar = setup.rig.cpar
    miss_block = [np.linalg.norm(px - _project(xyz, [cals[c]], cpar)[:, 0], axis=1)
                  for c, (xyz, px) in enumerate(anchors.per_camera())]
    pts = _triangulate(tracers, cals, cpar, setup.vpar)
    miss = np.linalg.norm(_project(pts, cals, cpar) - tracers, axis=2)
    return float(np.nanmedian(np.concatenate(miss_block))), float(np.nanmedian(miss))


def run_case(setup: Any, which: str, kind: str, size: float, block: str, seed: int, shares: tuple = SHARES,
             particles: int = 2000) -> list:
    cpar, vpar = setup.rig.cpar, setup.vpar
    truth, files, anchors, _ = situation(setup, which, kind, size, block, seed)
    tracers = truth.observe(bench.volume_points(setup, particles, seed=9 + seed), setup.noise_px, np.random.default_rng(9 + seed))
    tracers = tracers[np.isfinite(tracers).all(axis=(1, 2))]
    rows = []

    def add(method: str, cals: list) -> None:
        g = bench.geometry(truth, cals, setup, n=1000)
        block_px, tracer_px = seen_without_truth(cals, setup, anchors, tracers)
        rows.append(dict(which=which, kind=kind, size=size, block=block, seed=seed, method=method, err3d=g.err3d_um,
                         nonrigid=g.nonrigid_um, disparity=g.disparity_px, block_px=block_px, tracer_px=tracer_px))

    add("start", files)
    add("no block", correct_with_fixed_points(files, cpar, vpar, tracers, free=FREE).cals)
    for share in shares:
        add(f"share {share:g}", correct_jointly(files, cpar, vpar, tracers, anchors=anchors.per_camera(), free=FREE,
                                                anchor_share=share).cals)
    return rows


def table(rows: list, column: str = "err3d") -> str:
    methods = list(dict.fromkeys(r["method"] for r in rows))
    out = ["| situation | error | block | " + " | ".join(methods) + " |", "|---|---|---|" + "---|" * len(methods)]
    for key in dict.fromkeys((r["which"], r["kind"], r["size"], r["block"]) for r in rows):
        mine = [r for r in rows if (r["which"], r["kind"], r["size"], r["block"]) == key]
        values = [np.mean([r[column] for r in mine if r["method"] == m]) for m in methods]
        fmt = "{:.0f}" if column in ("err3d", "nonrigid") else "{:.2f}"
        out.append(f"| {key[0]} | {key[1]} {key[2]:g} | {key[3]} | " + " | ".join(fmt.format(v) for v in values) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("yaml_file")
    parser.add_argument("--box", type=float, nargs=6, required=True)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        setup = bench.experiment_setup(args.yaml_file, np.array(args.box), noise_px=0.15)
    rows: list = []
    for which, kind, size in CASES:
        for block in BLOCKS:
            for seed in range(args.seeds):
                with contextlib.redirect_stdout(io.StringIO()):
                    rows += run_case(setup, which, kind, size, block, seed)
            Path(args.out).write_text(json.dumps(rows), encoding="utf-8")
            print(which, kind, size, block, flush=True)
    for column in ("err3d", "nonrigid", "disparity"):
        print(f"\n## {column}\n\n{table(rows, column)}")


if __name__ == "__main__":
    main()
