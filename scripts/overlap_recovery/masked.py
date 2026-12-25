"""Masked interval benchmark with unrestricted endpoint search and hidden midpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import benchmark as bm
from . import experimental, search


def predict(xyz, edges, pixels, f, g, reader):
    # Explicitly strip observations and link information inside the gap.
    outer = {t for t in xyz if f - 5 <= t <= f or g <= t <= g + 5}
    x = {t: xyz[t] for t in outer}
    p = {t: pixels[t] for t in outer}
    e = {row for row in edges if row[0] in outer and row[2] in outer}
    a, b = search.boundary(x, p, e, f, True), search.boundary(x, p, e, g, False)
    if not len(a[0]) or not len(b[0]):
        raise ValueError("Insufficient boundary observations")
    i, j = search.pool(a, b, g - f)
    costs = search.score(a, b, i, j, g - f, lambda step: reader(f + step))
    ranks = {k: search.select(i, j, c) for k, c in costs.items()}
    return a, b, i, j, ranks


def evaluate(prediction, edges, ids, midimage, f, g):
    a, b, i, j, ranks = prediction
    n = min(len(a[0]), len(b[0]))
    budget = int(0.8 * n)
    # Stored continuation is a consistency proxy. It cannot certify identity.
    successors = {(t, k): l for t, k, u, l in edges if f <= t < g}
    target = a[0].copy()
    for t in range(f, g):
        target = np.array([successors.get((t, k), -1) for k in target])
    available = np.isin(target, b[0])
    known = available[i] & (target[i] == b[0][j])
    eligible = np.flatnonzero(available)
    meta = dict(
        left=len(a[0]),
        right=len(b[0]),
        budget=budget,
        choices=len(i),
        continuous=len(eligible),
        in_pool=int(known.sum()),
    )
    if ids is not None:
        start = ids[f][a[0]]
        end = ids[g][b[0]]
        meta.update(
            truth_possible=int(np.isin(start, end[end >= 0]).sum()),
            truth_in_pool=int(((start[i] == end[j]) & (start[i] >= 0)).sum()),
        )
    # Scores use the same midpoint interpolation to compare assignments.
    # Separately check different interpolations on the SAME accepted endpoints.
    output = {}
    for name, rank in ranks.items():
        if len(rank) < budget:
            raise ValueError("Budget exceeds available candidates")
        choice = rank[:budget]
        r, c = i[choice], j[choice]
        linear = search.paths(a, b, r, c, g - f, 0.5, False)
        curve = search.paths(a, b, r, c, g - f, 0.5)
        values = {}
        for method, coords in [
            ("line", linear),
            ("curve", curve),
            ("half", (linear + curve) / 2),
            ("adaptive", search.adaptive(linear, curve, b[3][c] - a[3][r])),
        ]:
            light = search.contrast(midimage, coords)
            values[method] = float(search.average(light).sum())
        z = dict(
            **values,
            covered=int(np.isfinite(light).any(1).sum()),
            same=int(known[choice].sum()),
            different=int((available[r] & ~known[choice]).sum()),
            full_same=int(known[rank].sum()),
            ranked=len(rank),
        )
        if ids is not None:
            ok = (start[r] >= 0) & (end[c] >= 0)
            z.update(
                correct=int((ok & (start[r] == end[c])).sum()),
                switch=int((ok & (start[r] != end[c])).sum()),
                unknown=int((~ok).sum()),
            )
        output[name] = z
    return dict(first=f, span=g - f, **meta, scores=output)


def run(root, name, extra=False):
    syn = name == "syn"
    d = root / (
        "Synthetic-CompleteTest/syn1/test" if syn else "CompleteTest/" + name + "/test"
    )
    blocks = (
        [101, 201, 301] if syn else ([601, 1601, 3601] if extra else [101, 2101, 4101])
    )
    for lo in blocks:
        x, e, p = (bm.reference.load_reference if syn else experimental.load)(
            d, lo, lo + 99
        )

        def read(t):
            return experimental.read_views(d, t)

        trials = []
        for f in (lo + 25,) if extra and syn else (lo + 6, lo + 52):
            for dt in (6, 18, 36):
                trials.append((f, dt, predict(x, e, p, f, f + dt, read)))
        ids = (
            bm.labels(x, dict(np.load(d.parents[1] / "truth/truth.npz")), 0.35)
            if syn
            else None
        )
        for f, dt, pred in trials:
            row = evaluate(pred, e, ids, read(f + dt // 2), f, f + dt)
            print(json.dumps(dict(dataset=name, **row)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", choices=["syn", "wp1", "wp2"])
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    run(args.root, args.dataset, args.extra)
