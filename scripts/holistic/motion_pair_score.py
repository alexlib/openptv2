"""Measure stereo candidate survival before 3D assignment."""

import json
import sys
from pathlib import Path

import numpy as np


def values(a, kind, w):
    z = a[:, 2] ** 2
    if kind == "geometry":
        return z
    if kind == "quality":
        return z + w * a[:, 7]
    return z + w * np.where(
        a[:, 5] > 0, np.minimum(a[:, 4 if kind == "shuffle" else 3], 1.25) ** 2, 0
    )


def main(root):
    sets = sorted((root / "pairs").glob("*.npy"))
    assert len(sets) == 20
    dev = np.vstack([np.load(f) for f in sets[:10]])
    good = dev[:, 6] == 1
    bad = dev[:, 6] == 0
    output = {}
    for kind in ["geometry", "quality", "shuffle", "velocity"]:
        scores = []
        for w in [0] if kind == "geometry" else [0.0625, 0.25, 1, 4, 16]:
            q = values(dev, kind, w)
            cap = np.quantile(q[good], 0.99)
            scores.append((int(np.count_nonzero(bad & (q <= cap))), w, float(cap)))
        _, weight, cut = min(scores)
        runs = []
        for f in sets[10:]:
            a = np.load(f)
            z = values(a, kind, weight)
            keys = a[:, 0] * 100000 + a[:, 1]
            _, g = np.unique(keys, return_inverse=True)
            truth = a[:, 6] == 1
            ref = np.full(g.max() + 1, np.nan)
            assert len(np.unique(g[truth])) == truth.sum()
            ref[g[truth]] = z[truth]
            # Treat equal scores conservatively. Include unlabelled distractors.
            ranks = np.bincount(g, weights=(z <= ref[g]))[g[truth]]
            counts = []
            for label in [1, 0, -1]:
                m = a[:, 6] == label
                counts.extend([m.sum(), np.sum(m & (z <= cut))])
            runs.append(
                [
                    *counts,
                    (ranks == 1).sum(),
                    (ranks <= 5).sum(),
                    (a[truth, 5] == 1).sum(),
                ]
            )
        totals = np.sum(runs, 0)
        n, k, b, h, u, v, first, five, cov = map(int, totals)
        print(
            kind,
            weight,
            round(cut, 4),
            totals,
            "retain",
            k / n,
            "false retained",
            h / b,
            "top1/5",
            first / n,
            five / n,
            "all per anchor",
            (k + h + v) / 30000,
        )
        output[kind] = dict(
            weight=weight,
            cut=cut,
            positive=n,
            kept=k,
            negative=b,
            kept_negative=h,
            unknown=u,
            kept_unknown=v,
            first=first,
            five=five,
            covered=cov,
            by_frame=np.array(runs).tolist(),
        )
    (root / "pair_scores.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
