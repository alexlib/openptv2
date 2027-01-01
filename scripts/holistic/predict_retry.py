"""Check whether incremental recovery protects previous assignments."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .comparison import truth
from .delay_bridge import append_gaps, recover
from .delay_data import WINDOWS
from .delay_trial import heldout, prepare
from .metrics import _match
from .predict_trial import keys
from .predictive import retry
from .stream_replay import segments


def trial(root, gt, seq, first, folder, omit):
    x, links, uv, used, cal, cp, r, cs, data = prepare(root, seq, first, folder, omit)
    floor = 0.4 if seq else 0.05
    base, _ = recover(x, links, uv, used, cal, cp, r)
    start = perf_counter()
    out = retry(base, x, links, uv, used, cal, cp, r, floor)
    elapsed = perf_counter() - start
    rev = [(len(x) - 1 - u, j, len(x) - 1 - t, i) for t, i, u, j in links]
    old, _ = recover(x[::-1], rev, uv[::-1], used[::-1], cal, cp, r)
    back = retry(old, x[::-1], rev, uv[::-1], used[::-1], cal, cp, r, floor)
    assert keys(out) == {
        (len(x) - 5 - t, j, i): tuple(ids[::-1].ravel()) for (t, i, j), _, ids in back
    }
    assert keys(base).items() <= keys(out).items()
    row = dict(
        seq=seq,
        first=first,
        omit=omit,
        added=len(out) - len(base),
        extra_ms=1000 * elapsed,
    )
    for name, gaps in [("before", base), ("after", out)]:
        pos, graph = append_gaps(x, links, gaps)
        row[name] = sum(len(g) - 1 for g in segments(graph))
        if not seq:
            a, stats = measure_gap(gt, pos, graph, first)
            if name == "before":
                ref = a
            else:
                row.update(gained=len(a - ref), lost=len(ref - a))
            row[name + "_switch"], row[name + "_unmatched"] = stats
        if omit >= 0:
            h = heldout(gaps, x, cs, cp, omit, data)
            row[name + "_hits"] = h["reserved"]
            row[name + "_control"] = h["reserved_control"]
    return row


def measure_gap(gt, pos, links, first):
    lab = []
    for t, x in enumerate(pos):
        m = gt["frame"] == first + t + 1
        k = _match(x, gt["pos_mm"][m], 0.03)
        lab.append(np.where(k >= 0, gt["particle_id"][m][k], -1))
    good = set()
    switch = miss = 0
    for g in segments(links):
        for (t, i), (u, j) in zip(g, g[1:]):
            a, b = lab[t][i], lab[u][j]
            if min(a, b) < 0:
                miss += 1
            elif a != b:
                switch += 1
            else:
                good.add((t, a))
    return good, (switch, miss)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    results = []
    for args in [
        (0, t, f, -1)
        for t, f in {
            **WINDOWS,
            59: "delay8_stb",
            26: "ray9_stb",
            0: "ray9test_stb",
        }.items()
    ] + [
        (s, t, f, c)
        for c in range(-1, 4)
        for t, f in [(1, "band46"), (53, "stereo46")]
        for s in (6, 7)
    ]:
        results.append(trial(root, gt, *args))
        print(results[-1], flush=True)
        pd.DataFrame(results).to_csv(root / "retry.csv", index=False)
