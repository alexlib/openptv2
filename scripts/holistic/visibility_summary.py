"""Export aggregate counts only."""

import sys
from pathlib import Path

import pandas as pd

KEY = ["seq", "first", "omit"]
ID = KEY + ["track"]


def summarize(root, dest):
    dest.mkdir(exist_ok=True)
    tracks = pd.read_csv(root / "tracks.csv")
    weak = pd.read_csv(root / "weak.csv")
    contrast = pd.read_csv(root / "contrast.csv").query("new==1")
    a = tracks.merge(weak, on=ID, validate="1:1")
    assert len(a) == len(tracks) == len(weak) == len(contrast) == 24870
    matched = []
    cohorts = []
    for key, d in a.groupby(KEY):
        labels = dict(zip(KEY, key, strict=True))
        for name in ["geo", "flux"]:
            for inside in [False, True]:
                ok = d[name].eq(True)
                if inside:
                    ok &= d.interior & d[name + "_interior"].eq(True)
                sub = d[ok]
                matched.append(
                    dict(
                        **labels,
                        method=name,
                        inside=inside,
                        n=len(sub),
                        unique_refs=sub[name + "_id"].nunique(),
                        new_zero=sub.zero.sum(),
                        new_relaxed=sub.relaxed_zero.sum(),
                        ref_relaxed=sub[name + "_relaxed_zero"].sum(),
                        new_repeat=sub.relaxed_three.sum(),
                        ref_repeat=sub[name + "_relaxed_three"].sum(),
                        ref_zero=sub[name + "_zero"].sum(),
                        new_three=sub.three.sum(),
                        ref_three=sub[name + "_three"].sum(),
                    )
                )
        for kind in ["all", "reserved", "zero", "wide"]:
            sub = d if kind == "all" else d[d[kind]]
            for inner in [False, True]:
                b = sub[sub.interior] if inner else sub
                cohorts.append(
                    dict(
                        **labels,
                        kind=kind,
                        inside=inner,
                        n=len(b),
                        off=(b.raw == 0).sum(),
                        relaxed_zero=b.relaxed_zero.sum(),
                        relaxed_three=b.relaxed_three.sum(),
                        eligible=(b.inside >= 5).sum(),
                        none=(b.center == 0).sum(),
                        slow=(b.speed < 0.01).sum(),
                        **{
                            k: (b[k] >= 3).sum()
                            for k in [
                                "center",
                                "east",
                                "west",
                                "north",
                                "south",
                                "time9",
                            ]
                        },
                    )
                )
    pd.DataFrame(matched).to_csv(dest / "matched.csv", index=False)
    pd.DataFrame(cohorts).to_csv(dest / "weak.csv", index=False)
    raw = []
    for key, d in contrast.groupby(KEY):
        for kind in ["zero", "wide"]:
            b = d[d[kind] & (d.valid >= 5)]
            for threshold in (3, 5, 10):
                raw.append(
                    dict(
                        zip(KEY, key, strict=True),
                        kind=kind,
                        threshold=threshold,
                        n=len(b),
                        **{
                            k: (b[k + str(threshold)] * 2 > b.valid).sum()
                            for k in ["center", "east", "west", "north", "south"]
                        },
                    )
                )
    pd.DataFrame(raw).to_csv(dest / "contrast.csv", index=False)
    pd.read_csv(root / "load.csv").to_csv(dest / "load.csv", index=False)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
