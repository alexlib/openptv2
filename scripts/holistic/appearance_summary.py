"""Export aggregate appearance results without raw records or track identifiers."""

import sys
from pathlib import Path

import pandas as pd


def summarize(root, output):
    a = pd.read_csv(root / "candidates.csv").query("seq>0").copy()
    a["budget"] = a.balance.gt(0).astype(int).where(a.balance.notna(), -1)
    a.groupby(["seq", "first", "omit", "budget", "vote"]).hit.agg(
        ["size", "sum"]
    ).to_csv(output / "gap_support.csv")
    d = pd.read_csv(root / "crossings.csv")
    d["ratio"] = d.total / (d.A + d.B)
    d["observations"] = 1
    columns = [
        "observations",
        "ratio",
        "positive",
        "negative",
        "geometry",
        "control",
        "midpoint",
        "weighted",
        "swapped",
    ]
    frames = []
    for label, g in [
        ("all", d),
        (
            "first_per_pair",
            d.sort_values("frame").drop_duplicates(["seq", "first", "omit", "pair"]),
        ),
    ]:
        s = g.groupby(["seq", "first", "omit"])[columns].sum().reset_index()
        s["sample"] = label
        frames.append(s)
    pd.concat(frames).to_csv(output / "crossing_sums.csv", index=False)
    b = pd.read_csv(root / "permutation.csv")
    b["confident"] = b.margin > 0.2
    b.groupby(["seq", "first", "omit", "confident"]).correct.agg(
        ["size", "sum"]
    ).to_csv(output / "swaps.csv")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
