"""One position per bubble from both rigs: the two rigs' matched copies of a bubble, triangulated with all their rays.

Each rig matches its four cameras on its own; a bubble both rigs see then has two copies a few mm apart. Here the
copies are paired (mutual nearest within --near mm in the same frame) and the bubble is triangulated once with the
pixels of all the cameras behind both copies (6 to 8 rays), with the 8-camera calibration (both rigs in one world).
Bubbles one rig sees keep that rig's position.

The gain is measured on rig A's tracks: the same track points, with rig A's position and with the fused one, and
the second difference |x[i+1] - 2 x[i] + x[i-1]| (noise) of each.

    uv run python bench/fuse_rigs.py --a RUN_A --a-store S --b RUN_B --b-store S --yaml-a Y --yaml-b Y \
        [--cal cal_selfcal_8cam] [--first 2101 --last 2300] [--near 6]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import sys
from pathlib import Path

import numpy as np
import zarr
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bubble_selfcal import triangulate  # noqa: E402
from track_quality import load, second_differences, unit_scale  # noqa: E402


def rig_setup(yaml_path: Path, cal_dir: Path):
    from openptv2.algorithms.calibration import Calibration
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import py_start_proc_c

    pm = ParameterManager()
    with contextlib.redirect_stdout(io.StringIO()):
        pm.from_yaml(yaml_path)
        cpar, _s, vpar, *_ = py_start_proc_c(pm)
    cals = []
    for p in pm.parameters["cal_ori"]["img_ori"][: pm.num_cams]:
        nm = Path(p).name
        c = Calibration()
        c.from_file(str(cal_dir / nm), str(cal_dir / nm.replace(".ori", ".addpar")))
        cals.append(c)
    return cpar, vpar, cals


def frame_points(store, f: int):
    """(xyz mm (n,3), pixels (n,4,2) NaN where a camera is missing)."""
    c = store["correspondences"][f"frame_{f:06d}"][:]
    xyz, ids = c[:, :3], c[:, 3:].astype(int)
    px = np.full((len(c), ids.shape[1], 2), np.nan)
    for k in range(ids.shape[1]):
        t = store["targets"][f"cam_{k}"][f"frame_{f:06d}"][:]
        ok = ids[:, k] >= 0
        px[ok, k] = t[ids[ok, k], 1:3]
    return xyz, px


def fuse_frame(sa, sb, f, near, cals8, cpar8, vpar):
    xa, pa = frame_points(sa, f)
    xb, pb = frame_points(sb, f)
    da, ja = cKDTree(xb).query(xa, distance_upper_bound=near)
    db, jb = cKDTree(xa).query(xb, distance_upper_bound=near)
    ia = np.flatnonzero(np.isfinite(da))
    ia = ia[jb[ja[ia]] == ia]  # mutual nearest
    px = np.concatenate([pa[ia], pb[ja[ia]]], axis=1)  # (m, 8, 2)
    fused = triangulate(px, cals8, cpar8, vpar)
    return xa, ia, fused, np.isfinite(px[..., 0]).sum(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--a-store", required=True)
    ap.add_argument("--b-store", required=True)
    ap.add_argument("--yaml-a", required=True)
    ap.add_argument("--yaml-b", required=True)
    ap.add_argument("--cal", default="cal_selfcal_8cam")
    ap.add_argument("--first", type=int, default=2101)
    ap.add_argument("--last", type=int, default=2300)
    ap.add_argument("--near", type=float, default=6.0)
    args = ap.parse_args()

    cpar, vpar, ca = rig_setup(args.a / args.yaml_a, args.a / args.cal)
    _cpb, _vpb, cb = rig_setup(args.b / args.yaml_b, args.b / args.cal)
    cpar8 = copy.copy(cpar)
    cpar8.num_cams = 8
    cals8 = ca + cb
    sa = zarr.open(str(args.a / "res" / args.a_store), mode="r")
    sb = zarr.open(str(args.b / "res" / args.b_store), mode="r")

    tj, tm, pos = load(args.a / "res" / args.a_store, first=args.first, last=args.last)
    s = unit_scale(pos)
    pos = pos * s
    fused_pos = pos.copy()
    is_fused = np.zeros(len(tj), bool)
    nrays, moved = [], []
    for f in range(args.first, args.last + 1):
        xa, ia, fused, n = fuse_frame(sa, sb, f, args.near, cals8, cpar8, vpar)
        rows = np.flatnonzero(tm == f)
        if not len(rows) or not len(ia):
            continue
        d, j = cKDTree(xa[ia]).query(pos[rows], distance_upper_bound=1e-3 * max(s, 1))  # track point = matched point
        ok = np.isfinite(d) & np.isfinite(fused[np.minimum(j, len(ia) - 1)]).all(1)
        fused_pos[rows[ok]] = fused[j[ok]]
        is_fused[rows[ok]] = True
        nrays.append(n[j[ok]])
        moved.append(np.linalg.norm(fused[j[ok]] - pos[rows[ok]], axis=1))
    nrays, moved = np.concatenate(nrays), np.concatenate(moved)
    print(f"rig A track points {len(tj)}, fused {is_fused.sum()} ({is_fused.mean():.0%}); rays per fused point "
          f"{np.bincount(nrays, minlength=9)[2:].tolist()} (2..8); moved p50/p90 {np.percentile(moved, [50, 90]).round(2)} mm")
    mid, a_old, _ = second_differences(tj, tm, pos)
    _m, a_new, _ = second_differences(tj, tm, fused_pos)
    all3 = is_fused[mid - 1] & is_fused[mid] & is_fused[mid + 1]
    for name, m in [("points whose 3 neighbours are all fused", all3), ("all inner points", np.ones(len(mid), bool))]:
        print(f"{name} ({m.sum()}): second difference p50/p90/p99 rig A "
              f"{np.percentile(a_old[m], [50, 90, 99]).round(2)} -> fused {np.percentile(a_new[m], [50, 90, 99]).round(2)} mm")


if __name__ == "__main__":
    main()
