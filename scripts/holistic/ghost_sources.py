"""Conservative attribution of observed camera peaks to rendered test_STB particles."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet

from .comparison import MANIFEST, _world
from .metrics import _match
from .stream_replay import segments


def source_ids(uv, g, c):
    k = f"cam{c + 1}_"
    visible = g[g[k + "rendered"] == 1]
    d, j = cKDTree(visible[[k + "u", k + "v"]].values + 0.5).query(uv, k=2)
    return np.where(
        (d[:, 0] <= 0.5) & (d[:, 1] > 1.0), visible.track_id.values[j[:, 0]], -1
    )


def audit_frame(x, ids, uv, g):
    gt = _world(g[["x", "y", "z"]].values)
    lab = _match(x, gt, 0.03)
    distance = cKDTree(gt).query(x)[0]
    parent = np.full(ids.shape, -1)
    for c in range(4):
        m = ids[:, c] >= 0
        parent[m, c] = source_ids(uv[c], g, c)[ids[m, c]]
    known = parent >= 0
    distinct = (np.diff(np.sort(parent, axis=1), axis=1) > 0).sum(1) + known.all(1)
    reliable = (known.sum(1) >= 3) & (distinct >= 2)
    ghost = reliable & (distance > 0.1)
    true_ids = g.track_id.values[lab[lab >= 0]]
    absent = (known & ~np.isin(parent, true_ids)).sum(1)
    return pd.DataFrame(
        dict(
            matched=lab >= 0,
            far=distance > 0.1,
            mixed=reliable,
            ghost=ghost,
            parents=distinct,
            absent=absent,
            views=(ids >= 0).sum(1),
            **{f"cam{c}": parent[:, c] for c in range(4)},
        )
    )


def run(root):
    raw = pd.read_csv(MANIFEST).query("78<=runtime_frame_0based<=90")
    results = []
    examples = []
    for mode in ["baseline", "stream"]:
        s = RunStore(root.parent / "stereo_stb" / f"{mode}.zarr", mode="r")
        blocks = BlockSet(s.root["linkage/ptv_is"])
        data = []
        links = []
        for t in range(78, 91):
            x, ids = s.read_correspondences(t)
            uv = [
                np.asarray(s.root[f"targets/cam_{c}/frame_{t:06d}"])[:, 1:3]
                for c in range(4)
            ]
            df = audit_frame(x, ids, uv, raw[raw.runtime_frame_0based == t])
            df["frame"] = t
            df["row"] = np.arange(len(x))
            data.append(df)
            if t < 90:
                links.extend(
                    (t - 78, i, t - 77, j)
                    for i, j in enumerate(blocks.read(t)["next"])
                    if j >= 0
                )
        table = pd.concat(data, ignore_index=True)
        offsets = np.cumsum([0] + list(map(len, data)))
        duration = np.ones(len(table), int)
        tracked = np.zeros(len(table), bool)
        ghost = table.ghost.values
        for group in segments(links):
            ix = np.array([offsets[t] + j for t, j in group])
            tracked[ix] = True
            runs = np.split(ix, np.where(np.diff(ghost[ix]))[0] + 1)
            for r in runs:
                duration[r] = len(r)
        table["tracked"] = tracked
        table["run"] = duration
        examples.append(table[table.ghost].assign(mode=mode))
        for key, g in [("all", table), ("tracked", table[tracked])]:
            z = g[g.ghost]
            results.append(
                dict(
                    mode=mode,
                    subset=key,
                    n=len(g),
                    unmatched=sum(~g.matched),
                    far=g.far.sum(),
                    mixed=g.mixed.sum(),
                    ghost=len(z),
                    triple=sum(z.views == 3),
                    missing_parent=sum(z.absent > 0),
                    three_parents=sum(z.parents >= 3),
                    longest=int(z.run.max()) if len(z) and key == "tracked" else 0,
                    run3=sum(z.run >= 3),
                    run5=sum(z.run >= 5),
                )
            )
    pd.concat(examples).to_csv(root / "genealogy.csv", index=False)
    out = pd.DataFrame(results)
    print(out.to_string(index=False))
    out.to_csv(root / "sources.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
