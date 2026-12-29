"""Trace the jet symmetric difference back to actual trajectories and pixels."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet
from scripts.holistic.jet_check import patch


def main(folder):
    src = folder / "False"
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    store = RunStore(src / "res/run.zarr", mode="r")
    pos = {}
    trees = {}
    quality = {}
    evidence = {}
    for t in range(1, 101):
        x, ids = store.read_correspondences(t)
        pos[t] = x
        trees[t] = cKDTree(x)
        errors = np.full(ids.shape, np.nan)
        ev = np.full((len(ids), 4, 3), np.nan)
        for i, c in enumerate(cs):
            missing = np.flatnonzero((ids[:, i] < 0) & ((ids >= 0).sum(1) >= 2))
            if len(missing):
                img = np.asarray(Image.open(src / f"img/cam{i}/{t:08d}.tif"))
                uv = project_pixels(x[missing], c, cp)
                xi, yi = np.round(uv - 0.5).T
                good = (
                    (xi >= 31)
                    & (xi < img.shape[1] - 31)
                    & (yi >= 7)
                    & (yi < img.shape[0] - 7)
                )
                for h, off in enumerate([0, 24, -24]):
                    ev[missing[good], i, h] = (
                        patch(img, uv[good] + [off, 0])[1] if good.any() else np.nan
                    )

            a = store.read_targets(i, t)
            uv = np.array([(z.x, z.y) for z in a])
            m = ids[:, i] >= 0
            errors[m, i] = np.linalg.norm(
                project_pixels(x[m], c, cp) - uv[ids[m, i]], axis=1
            )
        evidence[t] = ev
        quality[t] = np.c_[
            np.sum(ids >= 0, axis=1),
            np.nanmean(errors**2, axis=1) ** 0.5,
            trees[t].query(x, k=2)[0][:, 1],
        ]

    def edges(rev):
        path = folder / str(rev)
        prev, link = np.array([], dtype=int), np.array([], dtype=int)
        groups = {}
        raw = set()
        blocks = BlockSet(
            RunStore(path / "res/run.zarr", mode="r").root["linkage/ptv_is"]
        )
        for t in range(1, 101):
            block = blocks.read(101 - t if rev else t)
            dist, idx = trees[t].query(block["pos"])
            assert dist.max() < 1e-5 and len(np.unique(idx)) == len(idx)
            for i, k in enumerate(block["trajid"]):
                if k >= 0:
                    groups.setdefault(int(k), []).append((t, int(idx[i])))
            if t > 1:
                for i, k in enumerate(link):
                    if k >= 0:
                        raw.add((t - 1, int(prev[i]), int(idx[k])))
            prev, link = idx, block["prev" if rev else "next"]
        kept = {}
        for k, g in groups.items():
            for seg in np.split(
                np.array(g), np.where(np.diff(np.array(g)[:, 0]) != 1)[0] + 1
            ):
                if len(seg) < 5:
                    continue
                for (t, i), (_, j) in zip(seg, seg[1:]):
                    kept[t, i, j] = (k, len(seg), seg[0, 0], seg[-1, 0])
        assert kept.keys() <= raw
        return kept, raw

    a, ra = edges(False)
    b, rb = edges(True)
    print(len(a), len(b), len(a.keys() & b.keys()), len(ra), len(rb))
    rawone = [
        set(map(tuple, np.load(folder / f"jet_{x}.npy")))
        for x in ["forward", "backward"]
    ]
    print("one-way raw intersection", len(rawone[0] & rawone[1]))
    rows = []
    for name, kept, other, opposite in [("original", a, b, rb), ("reversed", b, a, ra)]:
        starts = {(t, i): j for t, i, j in opposite}
        ends = {(t, j): i for t, i, j in opposite}
        for (t, i, j), g in kept.items():
            if (t, i, j) in other:
                if name == "reversed":
                    continue
                why = "shared"
            elif (t, i, j) in opposite:
                why = "length_filter"
            elif (t, i) in starts or (t, j) in ends:
                why = "competing_partner"
            else:
                why = "missing_link"
            u, v = pos[t][i], pos[t + 1][j]
            q, r = quality[t][i], quality[t + 1][j]
            ev = np.stack([evidence[t][i], evidence[t + 1][j]])
            rows.append(
                [
                    np.isfinite(ev[..., 0]).sum(),
                    np.nansum(ev[..., 0]),
                    np.nansum(ev[..., 1:]),
                    name,
                    why,
                    t,
                    *g,
                    *u,
                    *v,
                    np.linalg.norm(v - u),
                    min(q[0], r[0]),
                    max(q[1], r[1]),
                    min(q[2], r[2]),
                    sum((t, i, j) in s for s in rawone),
                ]
            )
    d = pd.DataFrame(
        rows,
        columns="eligible hits controls order reason frame segment_id length start end x y z x_next y_next z_next step_mm views_min rms_max_px neighbor_mm one_way_votes".split(),
    )
    d["id"] = d.order + "-" + d.segment_id.astype(str) + "-" + d.start.astype(str)
    d["at_end"] = (d.frame == d.start) | (d.frame + 1 == d.end)
    d["long"] = d.length >= 20
    d["four"] = d.views_min == 4
    print(d.groupby("reason")[["eligible", "hits", "controls"]].sum())
    print(pd.crosstab(d.reason, d.order))
    print(
        d.groupby("reason")
        .agg(
            {
                "id": "nunique",
                "length": "median",
                "long": "mean",
                "at_end": "mean",
                "step_mm": "median",
                "four": "mean",
                "rms_max_px": "median",
                "neighbor_mm": "median",
            }
        )
        .to_string()
    )
    print(pd.crosstab(d.reason, d.views_min))
    print(d.groupby(["reason", "views_min"])[["eligible", "hits", "controls"]].sum())
    delta = d[d.reason != "shared"]
    print(
        "segments",
        delta.id.nunique(),
        delta.groupby("order").id.nunique(),
        "frames",
        delta.frame.nunique(),
    )
    print(pd.crosstab(d.reason, d.one_way_votes))
    print(delta.groupby("id").size().describe())
    delta.to_csv(folder / "disputed.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
