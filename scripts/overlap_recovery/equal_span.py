"""Compare at exactly three missing frames with an explicit OpenPTV2 extension.

Record the actual pair of reciprocal writes in memory, as the stored format
cannot reliably infer a step of four from row indices alone.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import benchmark as bm
from . import experimental, natural, residual


class _Trace(np.ndarray):
    def __new__(cls, arr, frame, kind, log):
        obj = arr.view(cls)
        obj.tag = (frame, kind, log)
        return obj

    def __setitem__(self, i, value):
        super().__setitem__(i, value)
        f, kind, log = self.tag
        log.append((kind, f, int(i), int(value)))


def extension(x, e, short):
    mem = bm.MemoryStore(x, e)
    log = []
    for f, (prev, nxt, pos) in mem.rows.items():
        mem.rows[f] = _Trace(prev, f, "in", log), _Trace(nxt, f, "out", log), pos
    stats = bm.relink_trajectory_gaps(
        "ptv_is",
        min(x),
        max(x),
        store=mem,
        max_gap=3,
        max_accel_err=0.4,
        require_bidir_vel=True,
        uniqueness_ratio=1.5,
    )
    assert len(log) == 2 * stats["bridged_gaps"]
    results = []
    for (a, f, i, j), (b, g, u, v) in zip(log[::2], log[1::2]):
        assert a == "out" and b == "in" and (u, v) == (j, i)
        results.append((f, i, g, j))
    assert set(short) == {row for row in results if row[2] - row[0] <= 3}
    return [row for row in results if row[2] - row[0] == 4]


def run(root, name, lo):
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
        assert t % 2
        return read(t)

    short, methods, _ = residual.discover(x, e, p, odd, limit=4, gate_base=4.0)
    stock = extension(x, e, short)
    budget = min(len(stock), *(len(v) for v in methods.values()))
    if budget != len(stock):
        raise ValueError(f"insufficient ranked proposals {budget} vs {len(stock)}")
    selected = {
        "stock": stock,
        **{k: [r[1:] for r in v[:budget]] for k, v in methods.items()},
    }
    labels = {}
    if syn:
        truth = dict(np.load(d.parents[1] / "truth/truth.npz"))
        labels = {str(tol): bm.labels(x, truth, tol) for tol in [0.35, 0.5]}

    def even(edge):
        f, i, g, j = edge
        assert g - f == 4
        a, b = p[f][i] - 0.5, p[g][j] - 0.5
        values = []
        for t in range(f + 1, g):
            if t % 2 == 0:
                xy = a + (b - a) * ((t - f) / 4)
                scores = residual.search.contrast(read(t), xy[None])[0]
                values.extend(scores[np.isfinite(scores)])
        return values

    stats = {}
    for key, rows in selected.items():
        stats[key] = dict(
            **natural.real_score(rows, even),
            **{t: natural.synthetic_score(rows, ids) for t, ids in labels.items()},
        )
    return dict(dataset=name, first=lo, stats=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for name in ("syn", "wp1", "wp2"):
        for lo in [101, 201, 301] if name == "syn" else [101, 2101, 4101]:
            print(json.dumps(run(args.root, name, lo)), flush=True)
