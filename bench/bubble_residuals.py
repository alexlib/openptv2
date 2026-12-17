"""Phase 0 of docs/plans/2026-12-12-two-rig-setup-recalibration.md: why do the cameras disagree on bubbles?

Reads a finished run (its parameters YAML, its calibration and ``res/run.zarr``). For every point matched in all
cameras, each camera's residual is the point's projection minus the blob it was matched to (px). Two causes leave
different marks:
  calibration  a smooth field: the same shift for every bubble at the same place in the volume. A smooth model of
               the residual (a polynomial in the 3D position, fitted per camera on the even frames) then predicts
               the residuals of the odd frames.
  glints       the blob is a glint, not the bubble's centre, and each camera sees a different glint. That shift
               depends on the bubble, not on the place: no smooth model predicts it. Blobs with another blob close
               by (the bubble's other glint) should then miss more than lone blobs.
Reported per camera: residual p50 / p90 (px); the share of the residual's variance a smooth field explains on the
held-out frames (degree 1, 2 and 3); the residual left after removing the degree-3 field; the median residual for
blobs with a neighbour within 5 px against lone blobs (none within 10 px), and by depth (thirds of the distance from
the camera). With --long N only points on tracks of N+ frames count (real bubbles; a wrong match rarely lasts).

usage: uv run python bench/bubble_residuals.py <run folder> --first F --last L [--long 10] [--yaml NAME] [--json out.json]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import warnings
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def poly(p: np.ndarray, degree: int) -> np.ndarray:
    """Monomials of the (normalised) 3D positions up to ``degree``."""
    cols = [np.ones(len(p))]
    for d in range(1, degree + 1):
        for idx in combinations_with_replacement(range(3), d):
            cols.append(np.prod(p[:, idx], axis=1))
    return np.column_stack(cols)


def explained(p: np.ndarray, r: np.ndarray, train: np.ndarray, degree: int) -> tuple[float, np.ndarray]:
    """Share of the held-out residual variance (both components) a smooth field fitted on ``train`` explains, and
    the held-out residual after removing it."""
    a = poly(p, degree)
    coef = np.linalg.lstsq(a[train], r[train], rcond=None)[0]
    test = ~train
    left = r[test] - a[test] @ coef
    return 1.0 - float((left ** 2).sum() / max((r[test] ** 2).sum(), 1e-12)), left


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--yaml", default="parameters_Run1.yaml")
    ap.add_argument("--long", type=int, default=0)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.loco import project_pixels
    from openptv2.pipeline.ptv import py_start_proc_c
    from openptv2.storage import RunStore

    run = a.run.expanduser().resolve()
    os.chdir(run)
    pm = ParameterManager()
    pm.from_yaml(run / a.yaml)
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, *_, cals, _ = py_start_proc_c(pm)
    cals = list(cals)
    n = len(cals)
    store = RunStore(run / "res" / "run.zarr", mode="r")
    centres = [np.array(cal.get_pos(), float) for cal in cals]

    frames = list(range(a.first, a.last + 1))
    on_long = {}
    if a.long:
        prv, nxt = {}, {}
        for f in frames:
            pv, nx, _ = store.read_linkage(f)
            prv[f], nxt[f] = np.asarray(pv), np.asarray(nx)
        fwd = {frames[-1]: np.ones(len(nxt[frames[-1]]), int)}
        for f in reversed(frames[:-1]):
            j = nxt[f]
            ok = (j >= 0) & (j < len(fwd[f + 1]))
            fwd[f] = np.ones(len(j), int)
            fwd[f][ok] += fwd[f + 1][j[ok]]
        bwd = {frames[0]: np.ones(len(prv[frames[0]]), int)}
        for f in frames[1:]:
            j = prv[f]
            ok = (j >= 0) & (j < len(bwd[f - 1]))
            bwd[f] = np.ones(len(j), int)
            bwd[f][ok] += bwd[f - 1][j[ok]]
        on_long = {f: fwd[f] + bwd[f] - 1 >= a.long for f in frames}

    per = {c: {"res": [], "pos": [], "frame": [], "nb": [], "dist": []} for c in range(n)}
    for f in frames:
        pos, ids = store.read_correspondences(f)
        pos = np.asarray(pos, float).reshape(-1, 3)
        ids = np.asarray(ids)[:, :n] if len(pos) else np.zeros((0, n), int)
        full = (ids >= 0).all(1) & np.isfinite(pos).all(1)
        if a.long:
            if len(on_long[f]) != len(full):
                raise ValueError(f"frame {f}: {len(on_long[f])} linked points, {len(full)} matched points")
            full &= on_long[f]
        if not full.any():
            continue
        for c in range(n):
            xy = np.array([[t.x, t.y] for t in store.read_targets(c, f)])
            d_nb = cKDTree(xy).query(xy, k=2)[0][:, 1] if len(xy) > 1 else np.full(len(xy), np.inf)
            k = ids[full, c]
            per[c]["res"].append(project_pixels(pos[full], cals[c], cpar) - xy[k])
            per[c]["pos"].append(pos[full])
            per[c]["frame"].append(np.full(len(k), f))
            per[c]["nb"].append(d_nb[k])
            per[c]["dist"].append(np.linalg.norm(pos[full] - centres[c], axis=1))

    out = {}
    print(f"{run.name}, frames {a.first}-{a.last}" + (f", points on tracks of {a.long}+ frames" if a.long else ""))
    print(f"{'cam':>3s} {'points':>7s} {'p50 px':>6s} {'p90':>5s} {'field d1':>8s} {'d2':>5s} {'d3':>5s} "
          f"{'left p50':>8s} {'p90':>5s} {'glint pair':>10s} {'lone':>5s} {'near':>5s} {'mid':>5s} {'far':>5s} "
          f"{'mean dx':>7s} {'dy':>6s}")
    for c in range(n):
        r = np.concatenate(per[c]["res"])
        p = np.concatenate(per[c]["pos"])
        fr = np.concatenate(per[c]["frame"])
        nb = np.concatenate(per[c]["nb"])
        dist = np.concatenate(per[c]["dist"])
        p_n = (p - p.mean(0)) / p.std(0)
        train = fr % 2 == 0
        mag = np.linalg.norm(r, axis=1)
        ex = {d: explained(p_n, r, train, d) for d in (1, 2, 3)}
        left = np.linalg.norm(ex[3][1], axis=1)
        thirds = np.quantile(dist, [1 / 3, 2 / 3])
        depth = [float(np.median(mag[m])) for m in
                 (dist < thirds[0], (dist >= thirds[0]) & (dist < thirds[1]), dist >= thirds[1])]
        row = {
            "points": int(len(r)), "p50": float(np.median(mag)), "p90": float(np.percentile(mag, 90)),
            "field_share": {d: ex[d][0] for d in ex}, "left_p50": float(np.median(left)),
            "left_p90": float(np.percentile(left, 90)),
            "pair_p50": float(np.median(mag[nb < 5])) if (nb < 5).any() else float("nan"),
            "lone_p50": float(np.median(mag[nb > 10])) if (nb > 10).any() else float("nan"),
            "pair_share": float(np.mean(nb < 5)), "depth_p50": depth, "mean": r.mean(0).tolist(),
        }
        out[c + 1] = row
        print(f"{c + 1:3d} {row['points']:7d} {row['p50']:6.2f} {row['p90']:5.2f} {ex[1][0]:8.2f} {ex[2][0]:5.2f} "
              f"{ex[3][0]:5.2f} {row['left_p50']:8.2f} {row['left_p90']:5.2f} {row['pair_p50']:10.2f} "
              f"{row['lone_p50']:5.2f} {depth[0]:5.2f} {depth[1]:5.2f} {depth[2]:5.2f} {row['mean'][0]:7.2f} "
              f"{row['mean'][1]:6.2f}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
