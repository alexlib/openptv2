"""Paired identity, point loss, and omitted camera tests."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .comparison import truth
from .gap_audit import score
from .gap_measure import measured
from .identity_gap import gaps
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .predict_retry import measure_gap
from .release import eligible, release
from .stream_replay import segments
from .stream_stereo import exclusive
from .tracklet_extension import extend


def run(root, gt, seq, first, folder, omit, n=None):
    x, links, uv, own, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit, length=n
    )
    y, out, ids, _ = extend(x, links, uv, own, cs, cp, r, rounds=4)
    _, edges, _ = list(gaps(y, out, r))[-1]
    audit = {}
    owners = []
    z, graph, done, _ = measured(
        y, out, uv, ids, cs, cp, r, edges, 0.025, audit, owners
    )
    options = eligible(edges - done, audit)
    if not seq:
        base, _ = measure_gap(gt, z, graph, first)
    verify = "verify" in sys.argv[2:]
    for mode in ["replace"] if verify else ["free", "retain", "replace"]:
        start = perf_counter()
        v, g, o, kept, removed, refit, added = release(
            z, graph, uv, owners, cs, cp, r, options, mode
        )
        row = dict(
            seq=seq,
            first=first,
            frames=len(v),
            omit=omit,
            mode=mode,
            options=len(options),
            bridges=len(kept),
            removed=len(removed),
            refit=len(refit),
            added=sum(added),
            links=sum(len(p) - 1 for p in segments(g)),
        )
        if verify:
            row["ms"] = 1000 * (perf_counter() - start)
            last = len(z) - 1

            def reverse(e):
                return ((last - e[1][0], e[1][1]), (last - e[0][0], e[0][1]))

            bv, bg, bo, bk, br, bf, ba = release(
                z[::-1],
                [(last - u, j, last - t, i) for t, i, u, j in graph],
                uv[::-1],
                owners[::-1],
                cs,
                cp,
                r,
                {reverse(e) for e in options},
                mode,
            )
            assert kept == {reverse(e) for e in bk}
            assert set(removed) == {(last - t, i) for t, i in br}
            assert set(refit) == {(last - t, i) for t, i in bf}

            def physical(a, edges, ids, reverse_time):
                def node(t, i):
                    return (
                        last - t if reverse_time else t,
                        tuple(a[t][i]),
                        tuple(ids[t][i]),
                    )

                return {
                    (node(u, j), node(t, i))
                    if reverse_time
                    else (node(t, i), node(u, j))
                    for t, i, u, j in edges[len(graph) :]
                }

            assert physical(v, g, o, False) == physical(bv, bg, bo, True)
            if not seq:
                row.update(score(gt, first, z, v, g[: len(graph)], g))
        if not seq:
            good, (sw, miss) = measure_gap(gt, v, g, first)
            gain = loss = donor_true = 0
            for t, (a, b) in enumerate(zip(z, v, strict=True)):
                if not added[t]:
                    continue
                p = gt["pos_mm"][gt["frame"] == first + t + 1]
                before = _match(a, p, 0.03)
                after = _match(b, p, 0.03)
                gain += len(set(after[after >= 0]) - set(before[before >= 0]))
                loss += len(set(before[before >= 0]) - set(after[after >= 0]))
                donor_true += sum(before[i] >= 0 for h, i in removed if h == t)
            row.update(
                correct=len(good),
                gained=len(good - base),
                lost=len(base - good),
                switches=sw,
                unknown=miss,
                point_gain=gain,
                point_loss=loss,
                removed_matched=donor_true,
            )
        if omit >= 0:
            hits = old = control = 0
            for t, k in enumerate(added):
                if not k:
                    continue
                idx = np.array([i for h, i in removed + refit if t == h], int)
                shared = np.delete(z[t], idx, axis=0)
                held = data[t][omit]
                free = np.ones(len(held), bool)

                def px(a):
                    return project_pixels(a, allcs[omit], cp)

                free[exclusive(px(shared), held, 1.5)[:, 1]] = False
                if len(idx):
                    old += len(exclusive(px(z[t][idx]), held[free], 1.5))
                changed = np.vstack(
                    (
                        v[t][-k:],
                        np.array(
                            [
                                v[t][i - sum(h == t and j < i for h, j in removed)]
                                for h, i in refit
                                if h == t
                            ]
                        ).reshape(-1, 3),
                    )
                )
                hits += len(exclusive(px(changed), held[free], 1.5))
                control += len(exclusive(px(changed) + [8, 0], held[free], 1.5))
            row.update(hits=hits, old=old, control=control)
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
        pd.DataFrame(rows).to_csv(
            root / ("verify.csv" if "verify" in sys.argv[2:] else "trial.csv"),
            index=False,
        )
