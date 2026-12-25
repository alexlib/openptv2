"""One-sided local 3D flow prior and held-out endpoint forecasts.

Run python -m scripts.overlap_recovery.flow_prior ROOT for Synthetic-CompleteTest.
The underlying stored links are frozen and can themselves reflect tracker lookahead.
"""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree


def _estimates(xyz, edges, keys, backward):
    # Index a link at its latest frame for history, earliest for future.
    inward = {}
    available = defaultdict(list)
    groups = defaultdict(list)
    for n, (f, i) in enumerate(keys):
        groups[f].append((n, i))
    for f, i, g, j in edges:
        if g <= f:
            raise ValueError("expected forward links")
        a, b = ((g, j), (f, i)) if backward else ((f, i), (g, j))
        if a in inward:
            raise ValueError("conflicting links")
        inward[a] = b
        if a[0] in groups:
            available[a[0]].append(a[1])

    median, secant, flow = np.full((3, len(keys), 3), np.nan)
    for frame, requests in groups.items():
        rows = np.array(sorted(available[frame]), dtype=int)
        if not len(rows):
            continue
        # Only links incident at the query time, all on the allowed side.
        origins = xyz[frame][rows]
        other = [inward[frame, i] for i in rows]
        delta = np.array([xyz[t][j] for t, j in other]) - origins
        v = delta / np.array([t - frame for t, j in other])[:, None]
        good = np.isfinite(v).all(1)
        rows, origins, v = rows[good], origins[good], v[good]
        if not len(rows):
            continue
        requests = [(n, i) for n, i in requests if np.isfinite(xyz[frame][i]).all()]
        if not requests:
            continue
        d, idx = cKDTree(origins).query(
            xyz[frame][[i for n, i in requests]],
            k=list(range(1, min(len(rows), 13) + 1)),
        )
        for (n, i), dist, indices in zip(requests, d, idx):
            a = (frame, i)
            steps = []
            for _ in range(3):
                if a not in inward:
                    break
                t, j = inward[a]
                step = (xyz[t][j] - xyz[a[0]][a[1]]) / (t - a[0])
                if not np.isfinite(step).all():
                    break
                steps.append(step)
                a = t, j
            if steps:
                median[n] = np.median(steps, axis=0)
                secant[n] = (xyz[a[0]][a[1]] - xyz[frame][i]) / (a[0] - frame)
                flow[n] = secant[n]
            # Exclude the query itself. Bound outlier influence with a
            # coordinate median and favour the nearest spatial samples.
            take = np.flatnonzero(rows[indices] != i)[:12]
            if len(take) < 3:
                continue
            neighbours = v[indices[take]]
            center = np.median(neighbours, axis=0)
            dev = np.linalg.norm(neighbours - center, axis=1)
            weights = 1 / np.maximum(dist[take], 1e-9) ** 2
            weights *= np.minimum(1.0, (2 * np.median(dev) + 1e-12) / (dev + 1e-12))
            local = np.average(neighbours, axis=0, weights=weights)
            # Longer endpoint histories receive more weight.
            flow[n] = (
                local
                if not steps
                else (len(steps) * secant[n] + local) / (len(steps) + 1)
            )
    return median, secant, flow


def velocities(xyz, edges, keys, backward):
    """Forward mm/frame. True uses history, False uses future. Missing is NaN.

    At least three other contemporaneous links are required for pooling.
    With fewer neighbours the endpoint's own secant is returned if available.
    """
    return _estimates(xyz, edges, keys, backward)[2]


def evaluate(root, first, last):
    """Evaluate actual broken ends against the same particle's future/past truth."""
    from .benchmark import labels
    from .reference import load_reference

    xyz, edges, _ = load_reference(root / "syn1/test", first, last)
    src = {(f, i) for f, i, g, j in edges}
    dst = {(g, j) for f, i, g, j in edges}
    predictions = []
    for backward, ends in [(True, dst - src), (False, src - dst)]:
        keys = sorted(ends)
        predictions.append(
            (
                1 if backward else -1,
                keys,
                np.array(_estimates(xyz, edges, keys, backward)),
            )
        )

    truth = dict(np.load(root / "truth/truth.npz"))
    ids = labels(xyz, truth, 0.5)
    selected = (truth["frame"] >= first) & (truth["frame"] <= last)
    positions = {
        (t, i): p
        for t, i, p in zip(
            truth["frame"][selected],
            truth["particle_id"][selected],
            truth["pos_mm"][selected],
        )
    }
    for dt in (2, 3):
        errors = []
        for sign, keys, est in predictions:
            for n, (t, i) in enumerate(keys):
                p = positions.get((t + sign * dt, ids[t][i]))
                if p is not None and np.isfinite(est[:, n]).all():
                    errors.append(
                        np.linalg.norm(xyz[t][i] + sign * dt * est[:, n] - p, axis=1)
                    )
        print(
            first,
            last,
            dt,
            len(errors),
            "median / secant / flow, mm p50 p90 p95",
            np.percentile(errors, [50, 90, 95], axis=0).T,
            flush=True,
        )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    evaluate(args.root, 101, 200)
    evaluate(args.root, 201, 300)
