"""Separate existing reconstructions from unused source detections on the jet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.storage import RunStore


def run(root):
    rows = []
    triples = []
    for name, folder in [("jet6", "conventional"), ("jet7", "sequence7")]:
        df = pd.read_csv(root / f"{name}_multi.csv")
        store = RunStore(root.parent / "jet_cal" / folder / "res/run.zarr", mode="r")
        for (frame, a), group in df.groupby(["frame", "a"]):
            _, refs = store.read_correspondences(int(frame))
            used = np.zeros(group.anchor.max() + 1, int)
            ok = refs[:, a] >= 0
            np.maximum.at(used, refs[ok, a], (refs[ok] >= 0).sum(1))
            for size, g in group.groupby(used[group.anchor]):
                if size == 3:
                    idx = ok & ((refs >= 0).sum(1) == 3)
                    missing = np.full(len(used), -1)
                    missing[refs[idx, a]] = np.argmin(refs[idx], axis=1)
                    for b, part in g.groupby("b"):
                        for suffix, held in zip(
                            "ab", sorted(set(range(4)) - {a, b}, reverse=True)
                        ):
                            other = 6 - a - b - held
                            for cam, sub in part.groupby(missing[part.anchor]):
                                role = {held: "held", other: "support", b: "partner"}[
                                    cam
                                ]
                                triples.append(
                                    dict(
                                        dataset=name,
                                        frame=frame,
                                        absent=role,
                                        tests=len(sub),
                                        **{
                                            k: int(sub[k + "hit" + suffix].sum())
                                            for k in "gmfrs"
                                        },
                                    )
                                )
                for method in "gmfrs":
                    hits = g[method + "hita"].astype(int) + g[method + "hitb"].astype(
                        int
                    )
                    controls = g[method + "ctrla"].astype(int) + g[
                        method + "ctrlb"
                    ].astype(int)
                    rows.append(
                        dict(
                            dataset=name,
                            frame=frame,
                            source=a,
                            views=size,
                            method=method,
                            tests=len(g) * 2,
                            hits=hits.sum(),
                            controls=controls.sum(),
                            anchors=g.anchor.nunique(),
                            supported=g.anchor[hits > 0].nunique(),
                            both=(hits == 2).sum(),
                        )
                    )
    table = pd.DataFrame(triples).groupby(["dataset", "frame", "absent"]).sum()
    table.to_csv(root / "jet_triples.csv")
    print(table.groupby(["dataset", "absent"]).sum())
    out = pd.DataFrame(rows)
    out.to_csv(root / "jet_anchors.csv", index=False)
    print(
        out.groupby(["dataset", "views", "method"])[
            ["tests", "hits", "controls", "anchors", "supported", "both"]
        ]
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
