"""Within-window permutations of real overlap signals, one observation per pair."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def costs(total, owner, partner):
    return np.abs(np.log(total / (owner + partner))).sum(axis=-1)


def run(d):
    rng = np.random.default_rng(1901)
    for (seq, first, omit), g in d.groupby(["seq", "first", "omit"]):
        g = g.sort_values("frame").drop_duplicates("pair")
        idx = rng.permutation(len(g))
        for a, b in idx[: len(idx) // 2 * 2].reshape(-1, 2):
            sample = g.iloc[[a, b]]
            if len(set("-".join(sample.pair).split("-"))) < 4:
                continue
            obs = sample.total.to_numpy()
            owner = sample.A.to_numpy()
            partner = sample.B.to_numpy()
            swap = rng.random(2) < 0.5
            x = np.where(swap, partner, owner)
            y = np.where(swap, owner, partner)
            keep = costs(obs, x, y)
            other = costs(obs, x, y[::-1])
            yield dict(
                seq=seq,
                first=first,
                omit=omit,
                correct=int(keep < other),
                tie=int(keep == other),
                margin=abs(other - keep),
                contrast=max(y) / min(y),
                true_cost=keep,
                wrong_cost=other,
            )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    pd.DataFrame(run(pd.read_csv(root / "crossings.csv"))).to_csv(
        root / "permutation.csv", index=False
    )
