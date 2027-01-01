"""Measure gap identity separately from adjacent links on fixed observations."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .comparison import truth
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .stream_stereo import exclusive
from .tracklet_extension import extend


def run(root, gt, seq, first, folder, omit, n=None):
    x, links, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, length=n
    )
    y, out, _, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    if not seq:
        labs = []
        for t, v in enumerate(y):
            m = gt["frame"] == first + t + 1
            a = _match(v, gt["pos_mm"][m], 0.03)
            labs.append(np.where(a >= 0, gt["particle_id"][m][a], -1))
    rev = [(len(y) - 1 - u, j, len(y) - 1 - t, i) for t, i, u, j in out]
    back = {
        name: {((len(y) - 1 - u, j), (len(y) - 1 - t, i)) for (t, i), (u, j) in edges}
        for name, edges, _ in gaps(y[::-1], rev, r)
    }
    for name, edges, stats in gaps(y, out, r):
        assert edges == back[name]
        row = dict(
            seq=seq,
            first=first,
            frames=len(y),
            omit=omit,
            mode=name,
            joins=len(edges),
            **stats,
        )
        if not seq:
            pairs = [(labs[t][i], labs[u][j]) for (t, i), (u, j) in edges]
            row.update(
                correct=sum(a == b and a >= 0 for a, b in pairs),
                switches=sum(a != b and min(a, b) >= 0 for a, b in pairs),
                unknown=sum(min(a, b) < 0 for a, b in pairs),
            )
        if omit >= 0:
            points = [[] for _ in y]
            for (t, i), (u, j) in sorted(edges):
                for h in range(t + 1, u):
                    points[h].append(((u - h) * y[t][i] + (h - t) * y[u][j]) / (u - t))
            hits = control = count = 0
            for h, v in enumerate(points):
                if not v:
                    continue
                held = data[h][omit]
                free = np.ones(len(held), bool)
                free[
                    exclusive(project_pixels(y[h], allcs[omit], cp), held, 1.5)[:, 1]
                ] = False
                px = project_pixels(np.array(v), allcs[omit], cp)
                hits += len(exclusive(px, held[free], 1.5))
                control += len(exclusive(px + [8, 0], held[free], 1.5))
                count += len(v)
            row.update(points=count, hits=hits, control=control)
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
    for args in (
        [(0, t, f, -1) for t, f in BLOCKS.items()]
        + [(0, t, "geo14", -1, n) for t, n in [(52, 7), (72, 5), (91, 9)]]
        + [
            (s, t, f, c)
            for c in range(-1, 4)
            for t, f in [(1, "band46"), (53, "stereo46")]
            for s in (6, 7)
        ]
    ):
        rows.extend(run(root, gt, *args))
        pd.DataFrame(rows).to_csv(root / "gap.csv", index=False)
