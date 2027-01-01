"""Audit measured new positions, switch origins and raw second differences."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .comparison import truth
from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .stream_replay import segments
from .tracklet_extension import extend
from .tracklet_trial import evidence


def score(gt, first, y, z, out, graph):
    lab = []
    truth = []
    for t, v in enumerate(z):
        m = gt["frame"] == first + t + 1
        p = gt["pos_mm"][m][np.argsort(gt["particle_id"][m])]
        truth.append(p)
        lab.append(_match(v, p, 0.03))
    old = set(out)
    good = sw = miss = new_sw = new_bad = 0
    errors = []
    dot = energy = 0.0
    for g in segments(graph):
        for (t, i), (u, j) in zip(g, g[1:]):
            a, b = lab[t][i], lab[u][j]
            if min(a, b) < 0:
                miss += 1
                new_bad += int((t, i, u, j) not in old)
            elif a != b:
                sw += 1
                new_sw += int((t, i, u, j) not in old)
            else:
                good += 1
        for a, b, c in zip(g, g[1:], g[2:]):
            if (*a, *b) in old and (*b, *c) in old:
                continue
            k = lab[a[0]][a[1]]
            if k < 0 or any(lab[t][i] != k for t, i in (b, c)):
                continue
            actual = truth[a[0]][k] - 2 * truth[b[0]][k] + truth[c[0]][k]
            obs = z[a[0]][a[1]] - 2 * z[b[0]][b[1]] + z[c[0]][c[1]]
            errors.append(1000 * np.linalg.norm(actual - obs))
            dot += obs @ actual
            energy += actual @ actual
    return dict(
        correct=good,
        switches=sw,
        unknown=miss,
        new_switch=new_sw,
        new_unknown=new_bad,
        triples=len(errors),
        dot=dot,
        energy=energy,
        over30=sum(e > 30 for e in errors),
    )


def run(root, gt, seq, first, folder, omit, n=None):
    x, links, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, length=n
    )
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    _, edges, _ = list(gaps(y, out, r))[-1]
    for tol in [0.05, 0.025]:
        z, graph, done, _ = measured(y, out, uv, ids, cs, cp, r, edges, tol)
        added = [(t, i, 0) for t, v in enumerate(z) for i in range(len(y[t]), len(v))]
        row = dict(
            seq=seq,
            first=first,
            frames=len(y),
            omit=omit,
            tol=tol,
            complete=len(done),
            added=len(added),
            new_edges=len(graph) - len(out),
            links=sum(len(g) - 1 for g in segments(graph)),
        )
        if not seq:
            row.update(score(gt, first, y, z, out, graph))
        if omit >= 0:
            row.update(evidence(y, z, added, [v[omit] for v in data], allcs[omit], cp))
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
        pd.DataFrame(rows).to_csv(root / "audit.csv", index=False)
