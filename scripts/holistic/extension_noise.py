"""Raw second differences for identity-correct triples with new points."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .comparison import truth
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .stream_replay import segments
from .tracklet_extension import extend


def audit(root, gt, first, folder, **settings):
    x, links, uv, owners, cs, cp, r, *_ = stage10(root, 0, first, folder)
    y, out, own, added = extend(x, links, uv, owners, cs, cp, r, rounds=4, **settings)
    actual = []
    labels = []
    for t, v in enumerate(y):
        idx = np.flatnonzero(gt["frame"] == first + t + 1)
        ids = gt["particle_id"][idx]
        assert np.array_equal(
            np.sort(ids), np.sort(gt["particle_id"][gt["frame"] == first + 1])
        )
        p = gt["pos_mm"][idx[np.argsort(ids)]]
        actual.append(p)
        labels.append(_match(v, p, 0.03))
    raw = np.diff(np.array(actual), n=2, axis=0)
    threshold = np.quantile(np.linalg.norm(raw, axis=2), 0.9)
    triples = np.array([g[k : k + 3] for g in segments(out) for k in range(len(g) - 2)])
    levels = [np.zeros(len(v), int) for v in y]
    for t, i, d in added:
        levels[t][i] = d + 1
    for t in range(1, len(y) - 1):
        a = triples[triples[:, 1, 0] == t, :, 1]
        ix = range(t - 1, t + 2)
        lab = np.array([labels[u][i] for u, i in zip(ix, a.T, strict=True)])
        ok = (lab[0] >= 0) & (lab == lab[0]).all(0)
        group = np.max([levels[u][i] for u, i in zip(ix, a.T, strict=True)], axis=0)[ok]
        obs = np.diff(
            np.array([y[u][i[ok]] for u, i in zip(ix, a.T, strict=True)]), n=2, axis=0
        )[0]
        ref = raw[t - 1, lab[0, ok]]
        yield pd.DataFrame(
            dict(
                group=group,
                error=1000 * np.linalg.norm(obs - ref, axis=1),
                dot=(obs * ref).sum(1),
                energy=(ref * ref).sum(1),
                tail=np.linalg.norm(ref, axis=1) >= threshold,
            )
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    mode = sys.argv[2] if len(sys.argv) > 2 else "normal"
    settings = {
        **{m: dict(direction=m) for m in ("covariance", "guard", "next2", "next3")},
        "normal": {},
        "rescue": dict(rescue_px=0.35),
        "wide": dict(tol=0.10),
        "iso65": dict(tol=0.065),
    }[mode]
    d = pd.concat(
        [
            v
            for first, folder in BLOCKS.items()
            for v in audit(root, gt, first, folder, **settings)
        ]
    )
    rows = []
    for k, g in d.groupby("group"):
        tail = g[g["tail"]]
        rows.append(
            dict(
                round=k,
                n=len(g),
                median=g.error.median(),
                p99=g.error.quantile(0.99),
                gain=g["dot"].sum() / g.energy.sum(),
                high=len(tail),
                high_gain=tail["dot"].sum() / tail.energy.sum(),
            )
        )
    print(pd.DataFrame(rows))
    pd.DataFrame(rows).to_csv(
        root / ("noise.csv" if mode == "normal" else f"noise_{mode}.csv"), index=False
    )
