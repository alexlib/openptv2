"""Summarize independent camera predictions separately from selected references."""

import sys
from pathlib import Path

import pandas as pd


def summarize(root):
    scores = []
    tests = []
    for name in ("stb", "jet6", "jet7"):
        df = pd.read_csv(root / f"{name}_multi.csv")
        lost = df.g1 & ~df.m1
        print(
            name,
            len(df),
            lost.sum(),
            df.loc[lost, "rate"].median(),
            df.loc[df.available, "rate"].median(),
        )
        for key in "gmfrs":
            win = df[key + "full_both"]
            scores.append(
                dict(
                    dataset=name,
                    method=key,
                    eligible=df.available.sum(),
                    pairs=df["size"].sum(),
                    queries=df[key + "count"].sum(),
                    rescued5=df.loc[lost, key + "5_both"].sum(),
                    rescued=win[lost].sum(),
                    gained=(win & ~df.gfull_both).sum(),
                    lost=(~win & df.gfull_both).sum(),
                    **{
                        f"k{k}": df[f"{key}{k}_both"].sum()
                        for k in [3, 5, 10, 20, "full"]
                    },
                )
            )
            for (a, b, t), piece in df.groupby(["a", "b", "frame"]):
                for suffix, c in zip(
                    "ab", sorted(set(range(4)) - {a, b}, reverse=True)
                ):
                    for subset, group in piece.groupby("available"):
                        tests.append(
                            dict(
                                dataset=name,
                                method=key,
                                a=a,
                                b=b,
                                frame=t,
                                held=c,
                                reference=subset,
                                total=len(group),
                                hit=group[key + "hit" + suffix].sum(),
                                control=group[key + "ctrl" + suffix].sum(),
                            )
                        )
    out = pd.DataFrame(scores)
    out.to_csv(root / "multiview.csv", index=False)
    print(out.to_string(index=False))
    audit = pd.DataFrame(tests)
    audit.to_csv(root / "held_view.csv", index=False)
    print(
        audit.groupby(["dataset", "reference", "method"])[
            ["total", "hit", "control"]
        ].sum()
    )
    print(audit.groupby(["dataset", "held", "method"]).hit.sum().unstack())


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
