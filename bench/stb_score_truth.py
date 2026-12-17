"""Score tracks against a synthetic case's truth (openptv-analysis ``truth.npz``: ``frame``, ``pos_mm`` per particle),
answer-checked like ``stb_vs_chain.py``: a point is right when its images lie within ``--tol-px`` of one true
particle's images in every camera that sees that particle (both projected with the case's calibration; 1 px allows
for a rendering calibration that differs from it), so a depth error the cameras cannot see is not counted wrong.

usage: uv run python bench/stb_score_truth.py <parameters.yaml> <truth.npz> <first> <last> (--tracks T.npz | --store S.zarr)
(docs/plans/2026-12-10-shake-the-box.md, S4)."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("svc", HERE / "stb_vs_chain.py")
svc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(svc)


def identity(truth, ids, cals, cpar, shape, tol_px, reach_mm=1.5, k=6):
    """``who(points, frame)``: the true particle id of each point (-1: none)."""
    from openptv2.stb.image_model import project
    from openptv2.stb.shake import visible

    trees = {f: cKDTree(t) for f, t in truth.items()}
    tpx = {f: project(t, cals, cpar) for f, t in truth.items()}
    seen = {f: visible(q, shape, 0.0) for f, q in tpx.items()}

    def who(p, f):
        if not len(p):
            return np.zeros(0, int)
        _, i = trees[f].query(p, k=k, distance_upper_bound=reach_mm)
        ok = i < len(truth[f])
        i = np.where(ok, i, 0)
        d = np.linalg.norm(project(p, cals, cpar)[:, None] - tpx[f][i], axis=-1)  # (N, k, C)
        worst = np.where(seen[f][i] & np.isfinite(d), d, 0.0).max(axis=-1)
        worst = np.where(ok & (seen[f][i].sum(-1) >= 2), worst, np.inf)
        best = worst.argmin(axis=1)
        rows = np.arange(len(p))
        return np.where(worst[rows, best] < tol_px, ids[f][i[rows, best]], -1)
    return who


def score(tracks, points, truth, ids, who):
    """``stb_vs_chain.score`` with particles known by id (a particle that leaves is replaced by a new one)."""
    from scipy.signal import savgol_filter

    frames = sorted(truth)
    at = {f: dict(zip(ids[f].tolist(), range(len(ids[f])), strict=True)) for f in frames}
    pw = {f: who(points[f], f) for f in frames}
    long, clean = [], []
    for p, fs in tracks:
        if len(p) < 5:
            continue
        pid = np.array([who(p[k : k + 1], int(f))[0] for k, f in enumerate(fs)])
        long.append(pid)
        if (pid >= 0).all() and (pid == pid[0]).all():
            clean.append((p, fs, int(pid[0])))
    pos_e, vel, acc = [], [], []
    for p, fs, pid in clean:
        true = np.array([truth[int(f)][at[int(f)][pid]] for f in fs])
        pos_e.append(np.linalg.norm(p - true, axis=1))
        if len(p) >= 9:
            for deriv, out in ((1, vel), (2, acc)):
                out.append(np.linalg.norm(savgol_filter(p, 9, 3, deriv=deriv, axis=0)
                                          - savgol_filter(true, 9, 3, deriv=deriv, axis=0), axis=1)[4:-4])

    def rms(xs):
        return float(np.sqrt(np.mean(np.concatenate(xs) ** 2))) if xs else float("nan")

    lengths = np.array([len(c[0]) for c in clean]) if clean else np.zeros(1)
    return dict(points=sum(len(pw[f]) for f in frames) / len(frames),
                ghosts_pct=100 * float(np.mean(np.concatenate([pw[f] < 0 for f in frames]))),
                found_pct=100 * float(np.mean([len(np.unique(pw[f][pw[f] >= 0])) / len(truth[f]) for f in frames])),
                clean_share_pct=100 * len(clean) / max(len(long), 1),
                clean_points_per_frame=float(lengths.sum()) / len(frames) if clean else 0.0,
                clean_len_median=float(np.median(lengths)),
                clean_points_in_20plus_pct=100 * float(lengths[lengths >= 20].sum() / max(lengths.sum(), 1)),
                pos_um=1000 * rms(pos_e), vel_um=1000 * rms(vel), acc_um=1000 * rms(acc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("truth")
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--tracks")
    ap.add_argument("--store")
    ap.add_argument("--tol-px", type=float, default=1.0)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import py_start_proc_c
    from openptv2.storage import RunStore

    pm = ParameterManager()
    pm.from_yaml(Path(a.yaml).resolve())
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, *_, cals, _ = py_start_proc_c(pm)
    cals = list(cals)
    frames = list(range(a.first, a.last + 1))
    z = np.load(a.truth)
    order = np.lexsort((z["particle_id"], z["frame"]))
    fr, pos, pid = z["frame"][order], z["pos_mm"][order], z["particle_id"][order]
    truth = {f: pos[fr == f] for f in frames}
    ids = {f: pid[fr == f] for f in frames}
    if a.tracks:
        t = np.load(a.tracks, allow_pickle=True)
        tracks = [(p, fs) for p, fs in zip(t["positions"], t["frames"], strict=True)
                  if fs[0] >= a.first and fs[-1] <= a.last]
        points = {f: [] for f in frames}
        for p, fs in tracks:
            for k, f in enumerate(fs):
                points[int(f)].append(p[k])
    else:
        tracks, points = svc.chain_tracks(RunStore(a.store, mode="r"), frames)
    points = {f: np.asarray(v).reshape(-1, 3) for f, v in points.items()}
    who = identity(truth, ids, cals, cpar, (cpar.imy, cpar.imx), a.tol_px)
    out = score(tracks, points, truth, ids, who)
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}))


if __name__ == "__main__":
    main()
