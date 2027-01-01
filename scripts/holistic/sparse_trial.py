"""Fragmentation, failure causes and held-out evidence for sparse histories."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .comparison import truth
from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .sparse_identity import histories
from .stream_stereo import exclusive
from .tracklet_extension import extend


def run(root, gt, seq, first, folder, omit, n=None):
    x, links, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, length=n
    )
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    _, edges, _ = list(gaps(y, out, r))[-1]
    audit = {}
    z, graph, done, _ = measured(y, out, uv, ids, cs, cp, r, edges, 0.025, audit)
    jumps = edges - done
    row = dict(seq=seq, first=first, frames=len(y), omit=omit, jumps=len(jumps))
    labels = []
    if not seq:
        for t, v in enumerate(z):
            m = gt["frame"] == first + t + 1
            a = _match(v, gt["pos_mm"][m], 0.03)
            labels.append(np.where(a >= 0, gt["particle_id"][m][a], -1))
    stats = Counter()
    points = [[] for _ in y]
    for a, b in sorted(jumps):
        t, i = a
        u, j = b
        causes = []
        for h in range(t + 1, u):
            reason, near, free = audit[(a, b), h]
            stats["frame_" + reason] += 1
            if reason not in ("fit", "isolated"):
                causes.append(reason)
            points[h].append(((u - h) * y[t][i] + (h - t) * y[u][j]) / (u - t))
        assert causes
        stats["gap_" + (causes[0] if len(set(causes)) == 1 else "mixed")] += 1
        if not seq:
            l = labels[t][i]
            m = labels[u][j]
            stats[
                "unknown" if min(l, m) < 0 else "correct" if l == m else "switch"
            ] += 1
    for runs in histories(graph, jumps):
        stats["before"] += len(runs)
        stats["after"] += 1
        stats["before10"] += sum(len(run) >= 10 for run in runs)
        stats["after10"] += sum(map(len, runs)) >= 10
        if len(runs) == 1:
            continue
        stats["joined"] += 1
        if not seq:
            lab = {labels[t][i] for run in runs for t, i in run}
            stats[
                "mixed_id"
                if len(lab - {-1}) > 1
                else "incomplete"
                if -1 in lab
                else "pure"
            ] += 1
    if omit >= 0:
        for t, p in enumerate(points):
            if not p:
                continue
            held = data[t][omit]
            free = np.ones(len(held), bool)
            free[exclusive(project_pixels(z[t], allcs[omit], cp), held, 1.5)[:, 1]] = (
                False
            )
            px = project_pixels(np.array(p), allcs[omit], cp)
            stats["points"] += len(p)
            stats["hits"] += len(exclusive(px, held[free], 1.5))
            stats["control"] += len(exclusive(px + [8, 0], held[free], 1.5))
    assert stats["before"] - stats["after"] == len(jumps)
    row.update(stats)
    print(row, flush=True)
    return row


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
        rows.append(run(root, gt, *args))
        pd.DataFrame(rows).fillna(0).to_csv(root / "sparse.csv", index=False)
