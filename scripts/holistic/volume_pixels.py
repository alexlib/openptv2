"""Test predictions in unused views of five-frame triple-only windows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .jet_check import read
from .pose_observations import centroid
from .reassign_pixels import peak
from .volume_field import XYZ, D, polynomial, reconstruct


def windows(g):
    # Exactly three cameras throughout, with the same omitted camera.
    g = g.sort_values(["track", "t"])
    result = []
    for name, offset in [("raw", 0), ("same", 1), ("other", 2), ("dx", 3), ("dy", 4)]:
        v = g[name].to_numpy()
        hits = np.lib.stride_tricks.sliding_window_view(v, 5)
        eligible = (g.track.values[4:] == g.track.values[:-4]) & (
            g.t.values[4:] - g.t.values[:-4] == 4
        )
        passed = (hits[:, 2] >= 20) & ((hits >= 20).sum(1) >= 4)
        if offset == 0:
            result = g.iloc[2:-2][
                [
                    "t",
                    "cam",
                    "track",
                    "seq",
                    "dist",
                    "u",
                    "v",
                    "x",
                    "y",
                    "z",
                    "strong_u",
                    "strong_v",
                    "maxval",
                    "err_raw",
                    "err_same",
                    "err_other",
                ]
            ].copy()
        result[name] = passed
        result[name + "_ok"] = np.isfinite(hits).all(1)
    return result[eligible & result.raw_ok & result.same_ok & result.other_ok]


def run(root):
    out = []
    for seq, folder in [(6, "conventional"), (7, "sequence7")]:
        src = root.parent / "jet_cal" / folder
        cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
        s = RunStore(src / "res/run.zarr", mode="r")
        train = [
            pd.read_csv(root / f"jet{k}.csv").query("t<=48") for k in [seq, 13 - seq]
        ]
        a = read(src)
        a = a[(a[:, 0] >= 0) & ~np.isin(a[:, 0], train[0].track)]
        for c in range(4):
            kept = [i for i in range(4) if i != c]
            records = []
            for t in range(51, 101):
                x, ids = s.read_correspondences(t)
                block = a[a[:, 1] == t]
                dist, j = cKDTree(x).query(block[:, 2:])
                assert np.all(dist < 1e-6)
                m = ((ids[j] >= 0).sum(1) == 3) & (ids[j, c] < 0)
                if not m.any():
                    continue
                uv = np.stack(
                    [
                        np.array([(z.x, z.y) for z in s.read_targets(i, t)])[
                            ids[j[m], i]
                        ]
                        for i in kept
                    ],
                    1,
                )
                records.append((block[m, :2], uv))
            keys, uv = [np.concatenate(p) for p in zip(*records)]
            x = reconstruct(uv, [cs[i] for i in kept], cp)
            p = project_pixels(x, cs[c], cp)
            preds = [p]
            for data in train:
                g = data[data.cam == c]
                preds.append(p + polynomial(g[XYZ].values, g[D].values, x))
            df = pd.DataFrame(keys, columns=["track", "t"]).assign(seq=seq, cam=c)
            df[XYZ] = x
            df[["strong_u", "strong_v"]] = preds[2] - p
            for t, ix in df.groupby("t").groups.items():
                with Image.open(src / f"img/cam{c}/{int(t):08d}.tif") as file:
                    img = np.asarray(file)
                tree = cKDTree([(z.x, z.y) for z in s.read_targets(c, int(t))])
                df.loc[ix, "dist"] = tree.query(p[ix])[0]
                df.loc[ix, ["u", "v"]] = p[ix]
                for k in ix:
                    u, v = p[k]
                    col, row = int(u), int(v)
                    patch = img[row - 12 : row + 13, col - 12 : col + 13]
                    df.loc[k, "maxval"] = (
                        patch.max() if patch.shape == (25, 25) else np.nan
                    )
                    spot = centroid(img, u, v)
                    for key, pred in zip(["raw", "same", "other"], preds):
                        df.loc[k, "err_" + key] = (
                            np.linalg.norm(spot - pred[k])
                            if spot is not None
                            else np.nan
                        )
                for key, pred in zip(
                    ["raw", "same", "other", "dx", "dy"],
                    [*preds, p + [8, 0], p + [0, 8]],
                ):
                    df.loc[ix, key] = [peak(img, *q) for q in pred[ix]]
            out.append(windows(df))
    result = pd.concat(out)
    result.to_csv(root / "windows.csv", index=False)
    print(result.groupby(["seq", "cam"])[["raw", "same", "other"]].sum())
    print(result.groupby("seq").size(), result.groupby("seq").track.nunique())
    for k in ["same", "other"]:
        print(
            k,
            "gains",
            sum(~result.raw & result[k]),
            "losses",
            sum(result.raw & ~result[k]),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
