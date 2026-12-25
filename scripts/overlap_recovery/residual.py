"""Find further links after stock short-gap repair, without a supplied gap length."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import benchmark as bm
from . import experimental, search


def discover(x, e, p, read, limit=18, gate_base=1.0):
    if not 4 <= limit <= 36:
        raise ValueError("Expected 4 to 36 frame intervals")
    # Freeze short links. Use only measured adjacent velocities to estimate slopes.
    stock = bm.stock(x, e, 0.4, True)
    outgoing = {(t, i) for t, i, g, j in e.union(stock)}
    incoming = {(g, j) for t, i, g, j in e.union(stock)}
    by_frame = {t: [] for t in x}
    for row in sorted(e):
        by_frame[row[0]].append(row)

    def endpoints(t, before):
        eligible = outgoing if before else incoming
        local = [row for s in range(t - 5, t + 5) for row in by_frame.get(s, [])]
        if not local:
            return None
        group = search.boundary(x, p, local, t, before)
        ix = [k for k, row in enumerate(group[0]) if (t, row) not in eligible]
        return tuple(a[ix] for a in group) if ix else None

    left = {t: endpoints(t, True) for t in x}
    right = {t: endpoints(t, False) for t in x}
    costs = {k: [] for k in ("motion", "smooth", "combined", "adaptive")}
    examples = []
    for f, a in left.items():
        if a is None:
            continue
        for dt in range(4, limit + 1):
            g = f + dt
            b = right.get(g)
            if b is None:
                continue
            i, j = search.pool(a, b, dt)
            delta = b[1][j] - a[1][i]
            err = np.maximum(
                np.linalg.norm(delta - dt * a[2][i], axis=1),
                np.linalg.norm(delta - dt * b[2][j], axis=1),
            )
            keep = err < gate_base + 0.1 * dt
            if not keep.any():
                continue
            i, j = i[keep], j[keep]
            # Only odd raw images for scoring. Reserve even images for evaluation.
            steps = [u for u in range(1, dt) if (f + u) % 2]
            if not steps:
                continue
            steps = [
                steps[k]
                for k in np.linspace(0, len(steps) - 1, min(4, len(steps)), dtype=int)
            ]
            scores = search.score(
                a, b, i, j, dt, lambda step: read(f + step), steps=steps
            )
            for k in costs:
                costs[k].extend(scores[k] + 0.12 * (dt - 1))
            examples.extend((f, int(a[0][r]), g, int(b[0][c])) for r, c in zip(i, j))
    if not examples:
        return stock, {}, 0
    first = np.unique([z[:2] for z in examples], axis=0, return_inverse=True)[1].ravel()
    last = np.unique([z[2:] for z in examples], axis=0, return_inverse=True)[1].ravel()
    results = {}
    for k, score in costs.items():
        order = search.select(first, last, np.array(score))
        results[k] = [(float(score[idx]), *examples[idx]) for idx in order]
    return stock, results, len(examples)


def evaluate(root, name, lo, export=None):
    syn = name == "syn"
    d = root / (
        "Synthetic-CompleteTest/syn1/test" if syn else "CompleteTest/" + name + "/test"
    )
    x, e, p = (bm.reference.load_reference if syn else experimental.load)(
        d, lo, lo + 99
    )

    @lru_cache(maxsize=100)
    def read(t):
        return experimental.read_views(d, t)

    def odd(t):
        if t % 2 == 0:
            raise ValueError("even image leaked into ranking")
        return read(t)

    stock, methods, n = discover(x, e, p, odd)
    if export is not None:
        with export.open("x") as stream:
            json.dump(methods, stream)
        return
    reference_events = {}
    if syn:
        truth = dict(np.load(d.parents[1] / "truth/truth.npz"))
        merged, clean = bm.visibility(d.parents[1], truth)
        original = {(t, i): (g, j) for t, i, g, j in e.union(stock)}
        for tol in (0.35, 0.5):
            labels = bm.labels(x, truth, tol)
            events = bm.episodes(labels, merged, clean)
            baseline = bm.connected(events, labels, original)
            reference_events[str(tol)] = (labels, events, baseline)
    from .swap import slope

    prev = {(g, j): (t, i) for t, i, g, j in e}
    nxt = {v: k for k, v in prev.items()}

    @lru_cache(maxsize=None)
    def check(f, i, g, j):
        t = min(
            (t for t in range(f + 1, g) if not t % 2), key=lambda t: abs(2 * t - f - g)
        )
        a, b = p[f][i] - 0.5, p[g][j] - 0.5
        # Identical observable for every ranking.
        pred = search.curve(
            a, b, slope(f, i, prev, p), slope(g, j, nxt, p), g - f, (t - f) / (g - f)
        )
        return float(search.average(search.contrast(read(t), pred[None]))[0])

    records = {}
    for count in (100, 300, 600):
        if not methods or min(map(len, methods.values())) < count:
            continue
        table = {}
        for k, r in methods.items():
            added = [z[1:] for z in r[:count]]
            stats = dict(
                mean_span=np.mean([g - f for f, i, g, j in added]),
                support=np.mean([check(*z) for z in added]),
            )
            if syn:
                from .natural import synthetic_score

                for key, (labels, events, baseline) in reference_events.items():
                    nxt_map = original.copy()
                    nxt_map.update({(t, i): (g, j) for t, i, g, j in added})
                    improved = bm.connected(events, labels, nxt_map)
                    stats[key] = dict(
                        **synthetic_score(added, labels),
                        gain=improved["events"] - baseline["events"],
                        frames=improved["affected_frames"]
                        - baseline["affected_frames"],
                    )
            table[k] = stats
        records[count] = table
    print(
        json.dumps(
            dict(
                name=name,
                first=lo,
                stock=len(stock),
                candidates=n,
                ranked={k: len(v) for k, v in methods.items()},
                results=records,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", choices=["syn", "wp1", "wp2"])
    parser.add_argument("--first", type=int)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export and not args.first:
        parser.error("--export requires --first")
    for lo in (
        [args.first]
        if args.first
        else ([101, 201, 301] if args.dataset == "syn" else [101, 2101, 4101])
    ):
        evaluate(args.root, args.dataset, lo, args.export)
