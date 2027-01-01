"""Measure proposed center replacements, keeping the Stage 6 links fixed."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels

from .comparison import truth
from .delay_data import WINDOWS
from .delay_trial import prepare
from .predict_center import reopen
from .stream_stereo import exclusive
from .symmetric_trial import measure


def evaluate(root, gt, seq, first, folder, omit):
    x, links, uv, used, cal, cp, r, cs, data = prepare(root, seq, first, folder, omit)
    floor = 0.4 if seq else 0.05
    start = perf_counter()
    updates, examined = reopen(x, links, uv, used, cal, cp, r, floor)
    ms = 1000 * (perf_counter() - start)
    rev = [(len(x) - 1 - u, j, len(x) - 1 - t, i) for t, i, u, j in links]
    back, _ = reopen(x[::-1], rev, uv[::-1], used[::-1], cal, cp, r, floor)
    y = list(x)
    assert set(updates) == {len(x) - 1 - t for t in back}
    hits = []
    for t, (idx, fit, ids) in updates.items():
        k, b, v = back[len(x) - 1 - t]
        np.testing.assert_array_equal(idx, k)
        np.testing.assert_array_equal(ids, v)
        np.testing.assert_allclose(fit, b, atol=1e-9, rtol=0)
        final = used[t].copy()
        final[idx] = ids
        for col in final.T:
            assert len(set(col[col >= 0])) == sum(col >= 0)
        y[t] = x[t].copy()
        y[t][idx] = fit
        if omit >= 0:
            for p in (x[t], y[t]):
                pairs = exclusive(project_pixels(p, cs[omit], cp), data[t][omit], 1.5)
                hits.append((len(pairs), len(set(idx) & set(pairs[:, 0]))))
    row = dict(
        seq=seq,
        first=first,
        omit=omit,
        ms=ms,
        examined=examined,
        changed=sum(len(g[0]) for g in updates.values()),
    )
    if not seq:
        a, old = measure(x, links, gt, first)
        b, new = measure(y, links, gt, first)
        row.update(
            gained=len(b - a),
            lost=len(a - b),
            switch_before=old["switch"],
            switch_after=new["switch"],
            missing_before=old["unmatched"],
            missing_after=new["unmatched"],
        )
    if omit >= 0:
        h = np.array(hits).reshape(-1, 2, 2).sum(0)
        row.update(before=h[0, 1], after=h[1, 1], net=h[1, 0] - h[0, 0])
    return row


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
        results.append(evaluate(root, gt, *args))
        print(results[-1], flush=True)
        pd.DataFrame(results).to_csv(root / "center.csv", index=False)
