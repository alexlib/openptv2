"""Local one-for-one reassignment, with old assignments kept unless contradicted."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .metrics import _match
from .motion_recovery import costs
from .motion_stereo import jacobian, motion, project
from .recovery_score import midpoint_bridge


def owner(ids, candidates):
    """-1 free, -2 multiple prior owners, otherwise unique prior row."""
    idx = np.full(candidates.shape, -1, int)
    for c in range(4):
        h = ids[:, c]
        idxmap = np.full(max(h.max(), candidates[:, c].max()) + 2, -1, int)
        idxmap[h[h >= 0]] = np.flatnonzero(h >= 0)
        idx[:, c] = idxmap[candidates[:, c]]
    row = idx.max(1)
    return np.where(((idx >= 0) & (idx != row[:, None])).any(1), -2, row)


def choose(candidates, owners, ends, score):
    taken = set()
    keep = []
    for k in np.argsort(score, kind="stable"):
        if not np.isfinite(score[k]):
            break
        keys = [(c, j) for c, j in enumerate(candidates[k]) if j >= 0]
        keys.extend([(4, owners[k]), (5, ends[k, 0]), (6, ends[k, 1])])
        if taken.isdisjoint(keys):
            taken.update(keys)
            keep.append(k)
    return np.array(keep, int)


def propose(store, t, cs, cp, base, ids, original):
    left, right = [store.read_correspondences(t + k)[0] for k in (-1, 1)]
    graph = cKDTree(left).sparse_distance_matrix(
        cKDTree(right), 0.5, output_type="coo_matrix"
    )
    mid = (left[graph.row] + right[graph.col]) / 2
    ends = np.c_[graph.row, graph.col]
    # Propose only where a missing or displaced center is plausible.
    mask = cKDTree(base).query(mid)[0] > 0.04
    mid, ends = mid[mask], ends[mask]
    xy = project(mid, cs, cp)
    nearest = []
    obs = []
    for c in range(4):
        pts = np.array([(z.x, z.y) for z in store.read_targets(c, t)])
        dist, index = cKDTree(pts).query(xy[:, c])
        nearest.append(np.where(dist <= 1.5, index, -1))
        obs.append(pts[index])
    nearest = np.stack(nearest, 1)
    obs = np.stack(obs, 1)
    own = owner(ids, nearest)
    valid = (
        (own >= 0)
        & (own < original)
        & ((ids[own] >= 0).sum(1) == 3)
        & ((nearest >= 0).sum(1) >= 3)
    )
    valid &= (nearest != ids[own]).any(1)
    mid, ends, nearest, obs, xy, own = [
        v[valid] for v in (mid, ends, nearest, obs, xy, own)
    ]
    seen = nearest >= 0
    mat = (jacobian(mid, cs, cp) * seen[:, :, None, None]).reshape(len(mid), 8, 3)
    step = (
        np.linalg.pinv(mat) @ ((obs - xy) * seen[:, :, None]).reshape(len(mid), 8, 1)
    )[:, :, 0]
    x = mid + step
    rms2 = (((project(x, cs, cp) - obs) ** 2).sum(2) * seen).sum(1) / seen.sum(1)
    score = rms2 + 0.5 * (step**2).sum(1) / 0.04**2
    oldscore, _ = midpoint_bridge(base[own], left, right)
    nearby = np.minimum(
        *[cKDTree(cloud).query(base[own])[0] for cloud in (left, right)]
    )
    d, _ = cKDTree(base).query(x, k=2)
    unique = (d[:, 0] > 0.03) & (np.linalg.norm(x - base[own], axis=1) > 0.06)
    return x, nearest, own, ends, score, oldscore, unique, nearby


def old_motion(t, store, ids, base, cs, cp):
    mask = ids >= 0
    v = np.zeros((len(ids), 4, 3, 2))
    q = np.zeros((len(ids), 4, 3))
    for c in range(4):
        frames = [
            np.array([(z.x, z.y) for z in store.read_targets(c, k)])
            for k in range(t - 2, t + 3)
        ]
        vel, qual = motion(frames, 4, paths=3)
        v[:, c] = vel[ids[:, c]]
        q[:, c] = qual[ids[:, c]]
    j = jacobian(base, cs, cp)[mask].reshape(-1, 3, 2, 3)
    fit, penalty, _ = costs(j, v[mask].reshape(-1, 3, 3, 2), q[mask].reshape(-1, 3, 3))
    return (fit + 0.25 * penalty).min(1)


def run(root):
    store = RunStore(CASE / "res/run_band.zarr", mode="r")
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    gt = truth()
    rows = []
    dest = root / "swaps"
    dest.mkdir(exist_ok=True)
    for t in range(52, 98):
        base, ids = store.read_correspondences(t)
        original = len(base)
        extra = np.load(root / "points" / f"{t:02}.npz")
        base = np.vstack([base, extra["raw"]])
        ids = np.vstack([ids, extra["ids"]])
        x, cand, own, ends, score, prior, unique, nearby = propose(
            store, t, cs, cp, base, ids, original
        )

        def labels(k, points):
            m = gt["frame"] == k + 1
            idx = _match(points, gt["pos_mm"][m], 0.03)
            return np.where(idx >= 0, gt["particle_id"][m][idx], -1)

        evidence = old_motion(t, store, ids[own], base[own], cs, cp)
        old = labels(t, base)
        m = gt["frame"] == t + 1
        loose = (_match(base, gt["pos_mm"][m], 0.10) >= 0).sum()
        left, right = [
            labels(f, store.read_correspondences(f)[0]) for f in (t - 1, t + 1)
        ]
        for mode, limit in [
            ("all", -1),
            ("weak", 0.5),
            ("absent", 1e30),
            ("isolated", -1),
            ("protected", -1),
            ("motion", 0.5),
        ]:
            eligible = unique & (score <= 0.2900767471080819) & (prior > limit)
            if mode in ("protected", "motion"):
                eligible &= evidence > 0.15371468376237257
            if mode in ("isolated", "protected"):
                eligible &= nearby > 0.25
            ix = choose(cand, own, ends, np.where(eligible, score, np.inf))
            new = base.copy()
            new[own[ix]] = x[ix]
            newids = ids.copy()
            newids[own[ix]] = cand[ix]
            for col in newids.T:
                assert len(np.unique(col[col >= 0])) == (col >= 0).sum()
            now = labels(t, new)
            a, b = set(old[old >= 0]), set(now[now >= 0])
            identity = now[own[ix]]
            both = (
                (identity >= 0)
                & (left[ends[ix, 0]] == identity)
                & (right[ends[ix, 1]] == identity)
            )
            rows.append(
                dict(
                    loose_delta=(_match(new, gt["pos_mm"][m], 0.10) >= 0).sum() - loose,
                    frame=t,
                    mode=mode,
                    proposed=len(x),
                    swaps=len(ix),
                    base=len(a),
                    correct=len(b),
                    gain=len(b - a),
                    loss=len(a - b),
                    old_valid=(old[own[ix]] >= 0).sum(),
                    new_valid=(identity >= 0).sum(),
                    both=both.sum(),
                    quad=((cand[ix] >= 0).sum(1) == 4).sum(),
                )
            )
            if mode == "protected":
                np.savez(
                    dest / f"{t:02}.npz",
                    rows=own[ix],
                    old=base[own[ix]],
                    new=x[ix],
                    old_ids=ids[own[ix]],
                    new_ids=cand[ix],
                    ends=ends[ix],
                )
        print(t, rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(root / "swaps.csv", index=False)
    print(df.groupby("mode").sum().to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
