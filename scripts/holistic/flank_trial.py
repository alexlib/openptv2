"""Diagnose anchor identity changes using flanking motion and nearby tracks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .ghost_compete import allocate
from .ghost_trial import targets
from .metrics import _match
from .skip_track import track
from .symmetric_trial import catalogue


def norm(x):
    return np.linalg.norm(x, axis=1)


def diagnostics(x, keys, centers):
    prev = {(t + 2, j): i for t, i, j, _ in keys}
    nxt = {(t, i): j for t, i, j, _ in keys}
    batches = []
    for t in range(0, len(x) - 2, 2):
        pairs = sorted((i, j) for u, i, j, _ in keys if u == t)
        if not pairs:
            continue
        a, b = np.array(pairs).T
        left = x[t][a]
        right = x[t + 2][b]
        jump = right - left
        mid = (left + right) / 2
        measured = np.array([centers[t, i, j][1] for i, j in pairs])
        errors = []
        alternative = []
        costs = []
        local = []
        for side, points in enumerate((left, right)):
            index = np.array(
                [nxt.get((t + 2, j), -1) for j in b]
                if side
                else [prev.get((t, i), -1) for i in a]
            )
            m = index >= 0
            cost = np.full(len(a), np.nan)
            error = cost.copy()
            alt = cost.copy()
            if m.any():
                neighbor = x[t + 4 if side else t - 2][index[m]]
                motion = neighbor - right[m] if side else left[m] - neighbor
                defect = (motion - jump[m]) if side else (jump[m] - motion)
                cost[m] = norm(defect)
                error[m] = norm(measured[m] - (mid[m] - defect / 8))
                predicted = right[m] - motion if side else left[m] + motion
                cloud = x[t] if side else x[t + 2]
                alt[m] = cKDTree(cloud).query(predicted)[0]
            alternative.append(alt)
            errors.append(error)
            costs.append(cost)
            if len(a) >= 9:
                ix = cKDTree(points).query(points, k=9)[1]
                idx = np.argsort(
                    ix == np.arange(len(ix))[:, None], axis=1, kind="stable"
                )[:, :8]
                ix = np.take_along_axis(ix, idx, axis=1)
                local.append(norm(jump - np.median(jump[ix], axis=1)))
            else:
                local.append(np.full(len(a), np.nan))
        batches.append(
            pd.DataFrame(
                dict(
                    t=t,
                    i=a,
                    j=b,
                    sides=np.isfinite(costs).sum(0),
                    low=np.fmin(*costs),
                    high=np.fmax(*costs),
                    field=np.minimum(*local),
                    center=np.fmin(*errors),
                    alt=np.fmin(*alternative),
                )
            )
        )
    return pd.concat(batches, ignore_index=True)


def case(root, seq, first, folder, gt):
    cfg = (
        CASE / "parameters_band.yaml"
        if not seq
        else root.parent
        / "jet_cal"
        / ("conventional" if seq == 6 else "sequence7")
        / "parameters_Run1.yaml"
    )
    cp, _, cs, _ = load_parameters(cfg)
    store = RunStore(
        root.parent / folder / (f"{seq}_all.zarr" if seq else "stream.zarr"), mode="r"
    )
    frames = range(first, first + (45 if seq else 13))
    uv = [targets(store, t) for t in frames]
    pos = [
        store.read_correspondences(t)[0] if (t - first) % 2 == 0 else None
        for t in frames
    ]
    radius = 1.3 if seq else 0.4
    sets = []
    for step, sym in [(1, False), (-1, False), (1, True)]:
        x = pos[::step]
        links, seen = track(
            x, uv[::step], cs, cp, radius, allocate, 0.5, True, symmetric=sym
        )
        sets.append(catalogue(x, links, seen, step)[1])
    f, b, s = sets
    shared = {k[:3] for k in f & b & s}
    df = diagnostics(x, s, catalogue(x, links, seen, 1)[0])
    df["shared"] = [
        key in shared for key in df[["t", "i", "j"]].itertuples(index=False, name=None)
    ]
    df["status"] = "jet"
    df["acc"] = np.nan
    if not seq:
        labels = {}
        tab = {}
        for t in range(len(x)):
            m = gt["frame"] == first + t + 1
            ids = gt["particle_id"][m]
            tab[t] = pd.DataFrame(gt["pos_mm"][m], index=ids)
            if t % 2 == 0:
                idx = _match(x[t], tab[t].values, 0.03)
                labels[t] = np.where(idx >= 0, ids[idx], -1)
        for t, g in df.groupby("t"):
            a, b = labels[t][g.i.values], labels[t + 2][g.j.values]
            df.loc[g.index, "status"] = np.where(
                np.minimum(a, b) < 0, "unknown", np.where(a == b, "same", "switch")
            )
            m = (a == b) & (a >= 0)
            p = a[m]
            df.loc[g.index[m], "acc"] = norm(
                tab[t].loc[p].values
                + tab[t + 2].loc[p].values
                - 2 * tab[t + 1].loc[p].values
            )
    df[["low", "high", "field", "center", "alt"]] /= radius
    df.to_csv(root / f"{seq}_{first}.csv", index=False)
    print(seq, first, df.groupby(["status", "sides"]).size(), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    for args in [
        (0, 78, "stereo_stb"),
        (0, 13, "sym6_stb"),
        (6, 1, "band46"),
        (7, 1, "band46"),
        (0, 39, "flank7_stb"),
    ]:
        case(root, *args, gt)
