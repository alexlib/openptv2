"""Assess natural 1–2 missing-frame bridges. Run with HiDImaging as root.

Synthetic endpoint labels are mutual 3D neighbours within 0.50 mm. Real
image support is the average across joins of the mean clipped local contrast
along the interpolated 2D path. Missing views are excluded and counted.
No real ranking uses the withheld pixels. The frozen tracks themselves
can reflect tracking lookahead. Image support cannot establish identity.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import benchmark, experimental, reference
from .bridge import propose
from .flow_prior import velocities
from .predict import ranked
from .support import path_evidence


def sample_support(edge, pixels, read):
    f, i, g, j = edge
    a, b = pixels[f][i] - 0.5, pixels[g][j] - 0.5
    values = []
    for t in range(f + 1, g):
        views = read(t)
        _, h, w = views.shape
        for c, (x, y) in enumerate(a + (b - a) * ((t - f) / (g - f))):
            if not (3 <= x < w - 4 and 3 <= y < h - 4):
                continue
            u, v = round(x), round(y)
            patch = views[c, v - 3 : v + 4, u - 3 : u + 4]
            contrast = float(patch[3, 3]) - np.median(patch)
            values.append(float(np.clip(contrast / 100, 0, 1)))
    return tuple(values)


def real_score(joins, sample):
    data = [sample(e) for e in joins]
    means = [np.mean(x) for x in data if x]
    return dict(
        joins=len(joins),
        covered=len(means),
        samples=sum(map(len, data)),
        possible=sum(4 * (g - f - 1) for f, i, g, j in joins),
        mean=float(np.mean(means)) if means else None,
        median=float(np.median(means)) if means else None,
        two_missing=sum(g - f == 3 for f, i, g, j in joins),
    )


def synthetic_score(joins, ids):
    same = switch = unknown = 0
    for f, i, g, j in joins:
        a, b = ids[f][i], ids[g][j]
        if min(a, b) < 0:
            unknown += 1
        elif a == b:
            same += 1
        else:
            switch += 1
    return dict(joins=len(joins), same=same, switch=switch, unknown=unknown)


def evaluate(root, name, first):
    synthetic = name == "synthetic"
    run = root / (
        "Synthetic-CompleteTest/syn1/test" if synthetic else f"CompleteTest/{name}/test"
    )
    loader = reference.load_reference if synthetic else experimental.load
    xyz, edges, pixels = loader(run, first, first + 99)
    pools = {
        "motion": ranked(xyz, edges, None, 0),
        "flow": propose(
            xyz, edges, min_gap=1, max_gap=2, gate=30, velocity_provider=velocities
        ),
    }
    if synthetic:
        pools["light"] = ranked(xyz, edges, path_evidence(run, pixels), 5)
    budgets = {
        tag: benchmark.stock(xyz, edges, accel, strict)
        for tag, accel, strict in [
            ("strict04", 0.4, True),
            ("strict08", 0.8, True),
            ("default08", 0.8, False),
        ]
    }
    if synthetic:
        truth = dict(np.load(root / "Synthetic-CompleteTest/truth/truth.npz"))
        ids = benchmark.labels(xyz, truth, 0.50)

        def score(joins):
            return synthetic_score(joins, ids)
    else:

        @lru_cache(maxsize=100)
        def read(t):
            return experimental.read_views(run, t)

        @lru_cache(maxsize=None)
        def sample(edge):
            return sample_support(edge, pixels, read)

        def score(joins):
            return real_score(joins, sample)

    report = dict(
        name=name, first=first, pools={k: len(v) for k, v in pools.items()}, budgets={}
    )
    for tag, stock in budgets.items():
        methods = {
            "stock": stock,
            **{k: [r[1:] for r in pool[: len(stock)]] for k, pool in pools.items()},
        }
        row = {k: score(joins) for k, joins in methods.items()}
        for k in pools:
            row[k]["shared_with_stock"] = len(set(methods[k]) & set(stock))
        report["budgets"][tag] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    print(
        json.dumps(
            [
                evaluate(root, name, first)
                for name, first in [
                    ("synthetic", 101),
                    ("synthetic", 201),
                    ("synthetic", 301),
                    ("wp1", 101),
                    ("wp2", 101),
                ]
            ],
            indent=2,
            allow_nan=False,
        )
    )
