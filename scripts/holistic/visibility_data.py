"""Reconstruct blind tracks and store local per-observation validation data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels

from .anchor_trial import baseline
from .anchorless import add, paths, screen, windows
from .stream_replay import segments
from .stream_stereo import exclusive


def cache(root, s, first, folder, omit):
    v, g, uv, o, cs, cp, r, allcs, data = baseline(root, s, first, folder, omit)
    raw = list(windows(v, uv, o, cs, cp, r))
    chains = list(paths(screen(raw, uv, cs, cp, -25, 30), 0))
    w, _ = add(v, g, chains)
    ref = sorted(segments(g))
    labels = [np.full(len(a), -1, int) for a in w]
    for i, chain in enumerate(ref):
        for t, j in chain:
            labels[t][j] = i
    obs = [[] for _ in w]
    for i, chain in enumerate(chains, len(ref)):
        for t, ids, _ in chain:
            labels[t][len(v[t]) + len(obs[t])] = i
            obs[t].append(ids)
    rows = []
    trees = [cKDTree(f[omit]) for f in data]
    for t, a in enumerate(w):
        n = len(v[t])
        px = project_pixels(a, allcs[omit], cp)
        held = data[t][omit]
        old, k = exclusive(px[:n], held, 1.5).T
        free = np.ones(len(held), bool)
        free[k] = False
        hit = np.zeros(len(a), bool)
        hit[old] = True
        hit[n + exclusive(px[n:], held[free], 1.5)[:, 0]] = True
        ids = np.vstack([o[t], *obs[t]])
        flux = np.zeros(ids.shape)
        for j, c in enumerate(i for i in range(4) if i != omit):
            f = np.load(root.parent / "appear19" / f"{s}_{first + t}_{c}.npy")
            assert len(f) == len(uv[t][j])
            ok = ids[:, j] >= 0
            flux[ok, j] = f[ids[ok, j]]
        dist = trees[t].query(px)[0]
        shifted = trees[t].query(px + [8, 0])[0]
        late = trees[(t + 9) % len(w)].query(px)[0]
        rows.append(
            np.column_stack(
                [
                    labels[t],
                    t * np.ones(len(a)),
                    np.arange(len(a)) >= n,
                    a,
                    px,
                    flux,
                    dist,
                    shifted,
                    late,
                    hit,
                ]
            )[labels[t] >= 0]
        )
    arr = np.vstack(rows)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    new = arr[arr[:, 2] > 0]
    count = np.bincount(new[:, 0].astype(int))[len(ref) :]
    hits = np.bincount(new[:, 0].astype(int), new[:, -1])[len(ref) :]
    df = pd.read_csv(Path(__file__).parent / "anchor_results/screen.csv")
    target = df.query("seq==@s and first==@first and omit==@omit").iloc[0]
    assert (len(count), len(new), hits.sum(), sum(hits == 0), sum(hits >= 3)) == tuple(
        target[["count", "points", "hits", "zero", "three"]]
    )
    np.save(root / f"{s}_{first}_{omit}.npy", arr)
    print(s, first, omit, len(ref), len(count), flush=True)


if __name__ == "__main__":
    for c in range(4):
        for t, f in [(1, "band46"), (53, "stereo46")]:
            cache(Path(sys.argv[1]).resolve(), int(sys.argv[2]), t, f, c)
