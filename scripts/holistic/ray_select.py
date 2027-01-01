"""Select suspect paths from training-window residuals, then test on later blocks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .ray_cache import config
from .ray_fit import adaptive_fit, observations, uncertainty
from .ray_trial import baseline, heldout


def batch(root, seq, first, omit):
    cs, cp = config(root, seq)
    data = dict(np.load(root / f"{seq}_{first}_{omit}.npz"))
    p = data["paths"]
    floor = 0.4 if seq else 0.05
    j, res, valid = observations(
        p, data["pixels"], [c for i, c in enumerate(cs) if i != omit], cp
    )
    sigma = np.sqrt(np.trace(uncertainty(j, res, valid, floor), axis1=-2, axis2=-1))
    base = baseline(p)
    new = adaptive_fit(p, j, res, valid, floor, "fast")
    stats = dict(risk=sigma.max(1))
    for key, (pred, acc) in [("base", base), ("new", new)]:
        if seq:
            dist = heldout(pred, cs, cp, omit, data)
            stats[key + "hits"] = (dist <= 0.5).sum(1)
        else:
            true = data["ref"]
            a = np.diff(true[:, 2:7], n=2, axis=1)
            stats["norm"] = (a * a).sum((1, 2))
            stats[key + "err"] = ((acc - a) ** 2).sum((1, 2))
            stats[key + "max"] = np.linalg.norm(
                pred[:, 3:6] - true[:, 3:6], axis=2
            ).max(1)
            stats[key + "score"] = stats[key + "max"] / sigma[:, 3:6].max(1)
    return pd.DataFrame(stats)


def run(root):
    rows = []
    for seq in [0, 6, 7]:
        if seq:
            train, test = [
                pd.concat([batch(root, seq, t, c) for c in range(4)]) for t in [1, 53]
            ]
        else:
            train, test = [
                pd.concat([batch(root, 0, t, -1) for t in group])
                for group in [[13, 39, 59, 78], [26, 0]]
            ]
        for q in [0, 0.25, 0.5, 0.75, 1.0]:
            threshold = np.quantile(train.risk, q)
            m = test.risk > threshold if 0 < q < 1 else np.full(len(test), q == 0)
            row = dict(seq=seq, q=q, threshold=threshold, n=len(test), chosen=m.sum())
            if seq:
                # These are scores under each whole catalog, not a re-matched hybrid.
                row.update(
                    tight_delta_selected=(test.newhits - test.basehits)[m].sum(),
                    tight_delta_other=(test.newhits - test.basehits)[~m].sum(),
                )
            else:
                err = np.where(m, test.newerr, test.baseerr)
                row.update(
                    relative=np.sqrt(err.sum() / test.norm.sum()),
                    tail_um=1000
                    * np.quantile(np.where(m, test.newmax, test.basemax), 0.99),
                )
                for key in ["base", "new"]:
                    multiplier = np.quantile(train[key + "score"], 0.95)
                    row[key + "mult"] = multiplier
                    row[key + "coverage"] = (test[key + "score"] <= multiplier).mean()
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(root / "selection.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
