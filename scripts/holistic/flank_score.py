"""Frozen screening thresholds in fractions of the two-frame search radius."""

import sys
from pathlib import Path

import pandas as pd


def screens(df):
    large = df.low > 0.10
    return dict(
        all=df.low >= 0,
        flank=large,
        field=large & (df.field > 0.10),
        center=large & (df.center > 0.025),
        alternative=large & (df.alt < 0.05),
        combined=large & (df.center > 0.025) & (df.alt < 0.05),
    )


def summary(df):
    top = df.acc >= df.acc.quantile(0.9)
    rows = []
    for name, mask in screens(df).items():
        g = df[mask]
        rows.append(
            dict(
                rule=name,
                n=len(g),
                same=sum(g.status == "same"),
                switch=sum(g.status == "switch"),
                unknown=sum(g.status == "unknown"),
                shared_switch=sum((g.status == "switch") & g.shared),
                one_side=sum(g.sides == 1),
                top=sum(mask & top),
            )
        )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = []
    for seq, t in [(0, 78), (0, 13), (0, 39), (6, 1), (7, 1)]:
        df = pd.read_csv(root / f"{seq}_{t}.csv")
        rows.extend(dict(seq=seq, first=t, **r) for r in summary(df))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(root / "screen.csv", index=False)
