"""Paired gap-assignment experiment against Stage 8, including camera rotation."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .comparison import truth
from .delay_bridge import append_gaps, recover
from .delay_data import WINDOWS
from .delay_trial import heldout, prepare
from .predictive import assign, parabolic, predict
from .skip_truth import score
from .stream_replay import segments


def keys(gaps):
    return {key: tuple(ids.ravel()) for key, _, ids in gaps}


def trial(root, gt, seq, first, folder, omit):
    x, links, uv, used, cal, cp, r, cs, data = prepare(root, seq, first, folder, omit)
    floor = 0.4 if seq else 0.05
    start = perf_counter()
    base, n = recover(x, links, uv, used, cal, cp, r)
    wall = perf_counter() - start
    old = keys(base)
    start = perf_counter()
    model = predict(x, links, uv, used, cal, cp, r, floor)
    prep = perf_counter() - start
    rev = [(len(x) - 1 - u, j, len(x) - 1 - t, i) for t, i, u, j in links]
    backward = predict(x[::-1], rev, uv[::-1], used[::-1], cal, cp, r, floor)
    for name, trim in [
        ("base", None),
        ("predict", None),
        ("trim", 4.0),
        ("parabola", 4.0),
    ]:
        if name == "parabola":
            start = perf_counter()
            model = parabolic(x, links, r, floor)
            prep = perf_counter() - start
            backward = parabolic(x[::-1], rev, r, floor)
        start = perf_counter()
        gaps = base if name == "base" else assign(model, uv, used, cal, cp, r, trim)
        elapsed = wall if name == "base" else prep + perf_counter() - start
        new = keys(gaps)
        if name != "base":
            back = assign(backward, uv[::-1], used[::-1], cal, cp, r, trim)
            assert new == {
                (len(x) - 5 - t, j, i): tuple(ids[::-1].ravel())
                for (t, i, j), _, ids in back
            }
        pos, out = append_gaps(x, links, gaps)
        gs = segments(out)
        row = dict(
            seq=seq,
            first=first,
            omit=omit,
            method=name,
            proposed=n,
            accepted=len(gaps),
            added=len(new.keys() - old.keys()),
            lost=len(old.keys() - new.keys()),
            changed=sum(new[k] != old[k] for k in new.keys() & old.keys()),
            ms=elapsed * 1000,
            links=sum(len(g) - 1 for g in gs),
        )
        if seq == 0:
            row.update(score(gt, pos, out, first))
        if omit >= 0:
            row.update(heldout(gaps, x, cs, cp, omit, data))
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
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
        rows.extend(trial(root, gt, *args))
        pd.DataFrame(rows).to_csv(root / "trial.csv", index=False)
