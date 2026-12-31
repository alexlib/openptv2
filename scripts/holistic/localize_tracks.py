"""Apply time-symmetric filters on existing conventional links before scoring."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from scipy.spatial import cKDTree

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet

from .comparison import CASE
from .localize_stb import robust
from .volume_field import reconstruct


def linked(root, frames):
    path = CASE / "res/run_band.zarr"
    store = RunStore(path, mode="r")
    links = BlockSet(zarr.open_group(str(path), mode="r")["linkage/ptv_is"])
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    data = []
    for t in frames:
        entry = dict(np.load(root / f"{t}.npz"))
        block = links.read(t)
        x, ids = store.read_correspondences(t)
        d, j = cKDTree(block["pos"]).query(x[(ids >= 0).all(1)])
        assert len(j) == len(entry["ids"]) and len(set(j)) == len(j) and d.max() < 1e-7
        data.append(dict(**entry, track=block["trajid"][j], t=np.full(len(j), t)))
    a = {k: np.concatenate([r[k] for r in data]) for k in data[0]}
    order = np.lexsort((a["t"], a["track"]))
    a = {k: v[order] for k, v in a.items()}
    return a, cs, cp


def run(root, frames):
    a, cs, cp = linked(root, frames)
    t, tr = a["t"], a["track"]
    assert not ((tr[1:] == tr[:-1]) & (t[1:] == t[:-1]) & (tr[1:] >= 0)).any()
    j = np.flatnonzero((tr[:-6] >= 0) & (tr[:-6] == tr[6:]) & (t[6:] - t[:-6] == 6)) + 3
    idx = j[:, None] + np.arange(-1, 2)
    labels = a["ids"][idx]
    valid = (labels >= 0).all(1) & (labels == labels[:, 1:2]).all(1)
    allids = a["ids"][j[:, None] + np.arange(-3, 4)]
    rows = []
    for name in ["stored", "radial", "log3"]:
        uv = a[name]
        z = reconstruct(uv, cs, cp)
        if name != "stored":
            z = robust(z, uv, cs, cp)
        avg = (z[idx - 1] + 2 * z[idx] + z[idx + 1]) / 4
        quad = (
            17 * z[idx] + 12 * (z[idx - 1] + z[idx + 1]) - 3 * (z[idx - 2] + z[idx + 2])
        ) / 35
        for filt, y in [("base", z[idx]), ("mean3", avg), ("quadratic5", quad)]:
            e = 1000 * (y - a["target"][idx])[valid]
            row = dict(
                method=name,
                filter=filt,
                windows=len(j),
                scored=valid.sum(),
                outer_uncertain=(valid & ~(allids == labels[:, 1:2]).all(1)).sum(),
            )
            for key, q in [
                ("x", e[:, 1]),
                ("v", (e[:, 2] - e[:, 0]) / 2),
                ("a", e[:, 2] - 2 * e[:, 1] + e[:, 0]),
            ]:
                row[key], row[key + "99"] = np.percentile(
                    np.linalg.norm(q, axis=1), [50, 99]
                )
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(root / "tracks.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), range(52, 65))
