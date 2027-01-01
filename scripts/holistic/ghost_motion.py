"""Check acceleration bias with fixed identities defined only by bounding anchors."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .ghost_trial import allocate, targets
from .metrics import _match
from .skip_track import refine, track


def run(root):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    s = RunStore(root.parent / "stereo_stb/stream.zarr", mode="r")
    gt = truth()
    ts = range(78, 91)
    uv = [targets(s, t) for t in ts]
    x = [s.read_correspondences(t)[0] for t in ts]
    tab = [
        pd.DataFrame(
            gt["pos_mm"][gt["frame"] == t + 1],
            index=gt["particle_id"][gt["frame"] == t + 1],
        )
        for t in ts
    ]
    links, seen = track(x, uv, cs, cp, 0.4, allocate)
    labels = {}
    for t in range(0, len(x), 2):
        k = _match(x[t], tab[t].values, 0.03)
        labels[t] = np.where(k >= 0, tab[t].index.values[k], -1)
    rows = []
    for (a, i, t, j), (u, k, b, l) in zip(links[::2], links[1::2], strict=True):
        assert (t, j) == (u, k)
        p = labels[a][i]
        if p >= 0 and p == labels[b][l]:
            rows.append((t, j, i, l, p))
    chunks = []
    for t in range(1, 12, 2):
        j, i, l, p = np.asarray([r[1:] for r in rows if r[0] == t]).T
        actual = tab[t].loc[p].values
        delta = (tab[t - 1].loc[p].values + tab[t + 1].loc[p].values) - 2 * actual
        mid = (x[t - 1][i] + x[t + 1][l]) / 2
        selective = refine(x[t][j], mid, seen[t][j], uv[t], cs, cp, 0.5, True)
        chunks.append(np.stack([x[t][j], mid, actual, delta, selective]))
    pos, mid, actual, delta, selective = np.concatenate(chunks, axis=1)
    mag = np.linalg.norm(delta, axis=1)
    out = []
    for scope, m in [("all", mag >= 0), ("top10", mag >= np.quantile(mag, 0.9))]:
        for w in (0.0, 0.5, 1.0, "selective"):
            fit = selective if w == "selective" else pos + w * (mid - pos)
            err = np.linalg.norm(fit - actual, axis=1)
            estimate = 2 * (mid - fit)
            out.append(
                dict(
                    scope=scope,
                    n=m.sum(),
                    weight=w,
                    median_mm=np.median(err[m]),
                    p99_mm=np.quantile(err[m], 0.99),
                    over30um=sum(err[m] > 0.03),
                    median_second_diff_error=np.median(
                        np.linalg.norm(estimate[m] - delta[m], axis=1)
                    ),
                    gain=(estimate[m] * delta[m]).sum() / (delta[m] ** 2).sum(),
                )
            )
    df = pd.DataFrame(out)
    print(df.to_string(index=False))
    df.to_csv(root / "motion.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
