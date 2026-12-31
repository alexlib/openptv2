"""Freeze the unused camera and change the three predictors, then reverse recordings."""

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
from .localize import locate
from .volume_field import UV, XYZ, D, polynomial, reconstruct


def extract(root, seq, raw=False):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    s = RunStore(src / "res/run.zarr", mode="r")
    link = read(src)
    g = (
        pd.read_csv(root.parent / "volume_trials/faint.csv")
        .query("seq==@seq")
        .sort_values(["track", "t"])
        .reset_index(drop=True)
    )
    keys = ["seq", "track", "t"]
    windows = pd.read_csv(root.parent / "volume_trials/windows.csv").query("cam==2")
    g = g.merge(windows[keys + UV], on=keys, validate="one_to_one", how="left")
    kept = [0, 1, 3]
    data = {}
    for t, b in g.groupby("t"):
        t = int(t)
        x, ids = s.read_correspondences(t)
        pts = (
            pd.DataFrame(link[link[:, 1] == t], columns=["track", "t", *XYZ])
            .query("track>=0")
            .set_index("track")
            .loc[b.track, XYZ]
            .values
        )
        dist, j = cKDTree(x).query(pts)
        assert (
            dist.max() < 1e-6 and (ids[j, 2] < 0).all() and (ids[j][:, kept] >= 0).all()
        )
        for i, c in enumerate(kept + [2]):
            if c == 2:
                uv = b[UV].values + b[D].values
            else:
                uv = np.array([(z.x, z.y) for z in s.read_targets(c, t)])[ids[j, c]]
            with Image.open(src / f"img/cam{c}/{t:08d}.tif") as f:
                for name, pt in locate(np.asarray(f), uv, True).items():
                    if name not in data:
                        data[name] = np.full((len(g), 4, 2), np.nan)
                    data[name][b.index, i] = pt
    if raw:
        return g, data, cs, cp
    models = {}
    for name, uv in data.items():
        x = reconstruct(uv[:, :3], [cs[c] for c in kept], cp)
        p = project_pixels(x, cs[2], cp)
        if name == "stored":
            np.testing.assert_allclose(p, g[UV].values, atol=1e-6, rtol=0)
        models[name] = (x, p)
    return g, models, {k: v[:, 3] for k, v in data.items() if k in ["stored", "radial"]}


def run(root):
    groups = {s: extract(root, s) for s in [6, 7]}
    rows = []
    comparison = []
    for seq, (g, models, targets) in groups.items():
        _, train, refs = groups[13 - seq]
        t = g.t.values
        tr = g.track.values
        i = np.flatnonzero((tr[2:] == tr[:-2]) & (t[2:] - t[:-2] == 2)) + 1
        for target, y in targets.items():
            for name, (x, p) in models.items():
                a, b = train[name]
                pred = p + polynomial(a, refs[target] - b, x)
                err = np.linalg.norm(y - pred, axis=1)
                blend = 0.5 * pred[i] + 0.25 * (pred[i - 1] + pred[i + 1])
                smooth = np.linalg.norm(y[i] - blend, axis=1)
                j = np.flatnonzero((tr[4:] == tr[:-4]) & (t[4:] - t[:-4] == 4)) + 2
                avg = (pred[j - 1] + 2 * pred[j] + pred[j + 1]) / 4
                quad = (
                    17 * pred[j]
                    + 12 * (pred[j - 1] + pred[j + 1])
                    - 3 * (pred[j - 2] + pred[j + 2])
                ) / 35
                if name == "stored":
                    baseline = err[j]
                for filt, pts in [
                    ("raw_prediction", pred[j]),
                    ("mean3", avg),
                    ("quadratic5", quad),
                ]:
                    dist = np.linalg.norm(y[j] - pts, axis=1)
                    paired = (
                        pd.DataFrame(dict(base=baseline, new=dist))
                        .groupby(tr[j])
                        .median()
                    )
                    delta = (paired.new - paired.base).values
                    rng = np.random.default_rng(11)
                    ci = np.percentile(
                        np.median(rng.choice(delta, (2000, len(delta))), axis=1),
                        [2.5, 97.5],
                    )
                    comparison.append(
                        dict(
                            seq=seq,
                            target=target,
                            method=name,
                            filter=filt,
                            n=len(j),
                            tracks=len(delta),
                            median=np.median(dist),
                            p90=np.percentile(dist, 90),
                            wins=sum(delta < 0),
                            delta=np.median(delta),
                            lo=ci[0],
                            hi=ci[1],
                        )
                    )
                rows.append(
                    dict(
                        seq=seq,
                        target=target,
                        method=name,
                        n=len(x),
                        raw=np.median(np.linalg.norm(y - p, axis=1)),
                        corrected=np.median(err),
                        p90=np.percentile(err, 90),
                        triples=len(i),
                        center=np.median(err[i]),
                        blend=np.median(smooth),
                        blend90=np.percentile(smooth, 90),
                        center90=np.percentile(err[i], 90),
                        wins=(smooth < err[i]).sum(),
                    )
                )
    pd.DataFrame(comparison).to_csv(root / "five.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    df.to_csv(root / "predict.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
