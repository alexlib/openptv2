"""Measure transfer of camera 2 residual fields across recordings and spot classes."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .localize import locate
from .volume_field import UV, XYZ, D, polynomial


def run(root):
    src = root.parent / "volume_trials"
    keys = ["seq", "t", "track"]
    weak = pd.read_csv(src / "faint.csv")[keys + D].merge(
        pd.read_csv(src / "windows.csv").query("cam==2")[keys + UV + XYZ],
        on=keys,
        validate="one_to_one",
    )
    strong = pd.concat(
        [
            pd.read_csv(src / f"jet{s}.csv").query("cam==2 and t<=48").assign(seq=s)
            for s in (6, 7)
        ]
    )
    df = pd.concat(
        [weak.assign(weak=True), strong.assign(weak=False)], ignore_index=True
    )
    for (seq, t), g in df.groupby(["seq", "t"]):
        path = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        uv = g[UV].values
        with Image.open(path / f"img/cam2/{int(t):08d}.tif") as im:
            result = locate(np.asarray(im), uv + g[D].values, True)
        for k, pt in result.items():
            df.loc[g.index, [k + "u", k + "v"]] = pt - uv
    rows = []
    for seq in (6, 7):
        train = df[df.seq != seq]
        test = df[(df.seq == seq) & df.weak]
        for name in result:
            cols = [name + "u", name + "v"]

            def predict(g):
                return polynomial(g[XYZ].values, g[cols].values, test[XYZ].values)

            a = predict(train[~train.weak])
            b = predict(train[train.weak])
            y = test[cols].values
            row = dict(
                seq=seq,
                method=name,
                n=len(test),
                nstrong=sum(~train.weak),
                nweak=sum(train.weak),
            )
            for k, d in dict(raw=y, strong=y - a, faint=y - b, gap=a - b).items():
                row[k], row[k + "90"] = np.percentile(
                    np.linalg.norm(d, axis=1), [50, 90]
                )
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv(root / "transfer.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
