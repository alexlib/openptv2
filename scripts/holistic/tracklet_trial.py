"""Blind tracklet extrapolation with paired synthetic scoring and jet holdouts."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .comparison import truth
from .link_ledger import BLOCKS, stage10
from .predict_retry import measure_gap
from .stream_replay import segments
from .stream_stereo import exclusive
from .tracklet_extension import extend


def evidence(x, y, added, data, cam, cp):
    hits = control = 0
    for t in set(a for a, _, _ in added):
        held = data[t]
        free = np.ones(len(held), bool)
        used = exclusive(project_pixels(x[t], cam, cp), held, 1.5)
        free[used[:, 1]] = False
        px = project_pixels(y[t][len(x[t]) :], cam, cp)
        hits += len(exclusive(px, held[free], 1.5))
        control += len(exclusive(px + [8, 0], held[free], 1.5))
    return dict(hits=hits, control=control)


def trial(root, gt, seq, first, folder, omit, variants=None):
    x, links, uv, owners, cs, cp, r, allcs, data = stage10(
        root, seq, first, folder, omit
    )
    for name, settings in variants or [
        ("base", dict(rounds=0)),
        ("three", dict(views=3)),
        ("space", dict(motion=False)),
        ("motion", {}),
        ("strict", dict(gate=0.7, tol=0.03)),
    ]:
        start = perf_counter()
        y, out, own, added = extend(x, links, uv, owners, cs, cp, r, **settings)
        elapsed = perf_counter() - start
        gs = segments(out)
        row = dict(
            seq=seq,
            first=first,
            omit=omit,
            method=name,
            ms=1000 * elapsed,
            added=len(added),
            links=sum(len(g) - 1 for g in gs),
            long=sum(len(g) >= 20 for g in gs),
        )
        if not seq:
            good, (switch, miss) = measure_gap(gt, y, out, first)
            if name == "base":
                base = good
            row.update(
                correct=len(good),
                gained=len(good - base),
                lost=len(base - good),
                switches=switch,
                unknown=miss,
            )
        if omit >= 0:
            row.update(evidence(x, y, added, [v[omit] for v in data], allcs[omit], cp))
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    variants = None
    if "gates" in sys.argv[2:]:
        variants = [("base", dict(rounds=0))] + [
            (name, dict(rounds=4, tol=value))
            for name, value in [("tight", 0.025), ("normal", 0.05), ("wide", 0.10)]
        ]
    if "rescue" in sys.argv[2:]:
        variants = [
            ("base", dict(rounds=0)),
            ("normal", dict(rounds=4)),
            ("rescue", dict(rounds=4, rescue_px=0.35)),
        ]
    rows = []
    for args in [(0, t, f, -1) for t, f in BLOCKS.items()] + [
        (s, t, f, c)
        for c in range(-1, 4)
        for t, f in [(1, "band46"), (53, "stereo46")]
        for s in (6, 7)
    ]:
        rows.extend(trial(root, gt, *args, variants=variants))
        pd.DataFrame(rows).to_csv(
            root
            / (
                "rescue.csv"
                if "rescue" in sys.argv[2:]
                else "gates.csv"
                if variants
                else "trial.csv"
            ),
            index=False,
        )
