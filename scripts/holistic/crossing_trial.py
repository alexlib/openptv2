"""Paired crossing stress cases. Coordinates in mm and time in frames."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .identity_gap import candidates, select


def scene(missing, noise, accel, seed=31415, pairs=500):
    rng = np.random.default_rng(seed)
    n = pairs * 2
    base = np.zeros((pairs, 3))
    base[:, 2] = np.arange(pairs) * 5.0
    center = np.repeat(base, 2, axis=0)
    center[1::2, 1] = rng.uniform(0.002, 0.025, pairs)
    v = np.zeros_like(center)
    v[:, 0] = 0.04
    v[::2, 1] = rng.uniform(0.002, 0.02, pairs)
    v[1::2, 1] = -v[::2, 1]
    a = rng.normal(size=(n, 3)) * accel
    ts = np.arange(missing + 6) - (missing + 5) / 2
    x = [
        center + v * t + 0.5 * a * t * t + rng.normal(size=(n, 3)) * noise
        if abs(t) > missing / 2
        else np.empty((0, 3))
        for t in ts
    ]
    graph = [
        (k, i, k + 1, i) for k in [0, 1, missing + 3, missing + 4] for i in range(n)
    ]
    return x, graph


def run():
    for missing in (1, 2, 4):
        for noise in (0.001, 0.005):
            for accel in (0.0, 0.002):
                x, graph = scene(missing, noise, accel)
                opts = list(candidates(x, graph, 0.4))
                for k, name in enumerate(("linear", "curved"), 1):
                    costs = {v[0]: v[k] for v in opts if v[k] < 1}
                    for margin in (0.15, 0.35):
                        picked, groups, _ = select(costs, margin)
                        right = sum(a[1] == b[1] for a, b in picked)
                        yield dict(
                            missing=missing,
                            noise=noise,
                            acceleration=accel,
                            mode=name,
                            margin=margin,
                            groups=groups,
                            correct=right,
                            wrong=len(picked) - right,
                            rejected=len(x[0]) - len(picked),
                        )


if __name__ == "__main__":
    pd.DataFrame(run()).to_csv(Path(sys.argv[1]) / "crossings.csv", index=False)
