"""Estimate the cost of allowing weak targets to start stereo searches."""

import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.storage import RunStore

from .metrics import _match
from .stream_peaks import Raster, points
from .volume_field import UV, D


def run(root):
    weak = pd.read_csv(root.parent / "volume_trials/faint.csv").merge(
        pd.read_csv(root.parent / "volume_trials/windows.csv").query("cam==2")[
            ["seq", "track", "t", *UV]
        ],
        on=["seq", "track", "t"],
        validate="one_to_one",
    )
    rows = []
    for seq in (6, 7):
        src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        store = RunStore(src / "res/run.zarr", mode="r")
        for wide in (False, True):
            d = Raster(root / "peaks.so", 2304, 1720, 55, 15, wide=wide)
            for t in range(53, 99):
                _, ids = store.read_correspondences(t)
                ids = ids[(ids >= 0).all(1)]
                g = weak[(weak.seq == seq) & (weak.t == t)]
                faint = g[UV].values + g[D].values
                for c in range(4):
                    ref = np.array([(p.x, p.y) for p in store.read_targets(c, t)])[
                        ids[:, c]
                    ]
                    with Image.open(src / f"img/cam{c}/{t:08d}.tif") as im:
                        img = np.asarray(im)
                    start = perf_counter_ns()
                    d.push(img)
                    data, dropped = d.finish()
                    ms = (perf_counter_ns() - start) / 1e6
                    del img
                    assert not dropped
                    for strong in (False, True):
                        uv = points(
                            data[(data["flags"] & 4) > 0] if strong else data, True
                        )
                        rows.append(
                            dict(
                                seq=seq,
                                wide=wide,
                                strong=strong,
                                t=t,
                                c=c,
                                ms=ms,
                                n=len(uv),
                                refs=len(ref),
                                hits=(_match(uv, ref, 1) >= 0).sum(),
                                weak=len(g) if c == 2 else 0,
                                recovered=(_match(uv, faint, 1) >= 0).sum()
                                if c == 2
                                else 0,
                            )
                        )
    df = pd.DataFrame(rows)
    summary = []
    for (seq, wide, strong), a in df.groupby(["seq", "wide", "strong"]):
        ms = a.groupby("t").ms.sum()
        summary.append(
            dict(
                seq=seq,
                wide=wide,
                strong=strong,
                n=a.n.mean(),
                four=a.hits.sum() / a.refs.sum(),
                weak=a.recovered.sum() / a.weak.sum(),
                set50=ms.median(),
                set95=ms.quantile(0.95),
            )
        )
    result = pd.DataFrame(summary)
    print(result.round(4).to_string(index=False))
    result.to_csv(root / "tiers.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
