"""Test a one-camera bias with real test_STB detections and fixed assignments."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .volume_field import polynomial, reconstruct


def shift(x):
    a, b, z = (x / 20).T
    return np.c_[0.6 * z + 0.25 * a * b, -0.45 * z + 0.15 * b**2]


def metrics(points, actual, ids, t):
    start = np.where((ids[2:] == ids[:-2]) & (t[2:] - t[:-2] == 2))[0]
    diff = points - actual
    err = np.linalg.norm(diff, axis=1) * 1000
    acceleration = (
        np.linalg.norm(diff[start] - 2 * diff[start + 1] + diff[start + 2], axis=1)
        * 1000
    )
    return dict(
        samples=len(err),
        triples=len(start),
        position=np.median(err),
        p90=np.percentile(err, 90),
        acc=np.median(acceleration),
        acc90=np.percentile(acceleration, 90),
    )


def run(root):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    s = RunStore(CASE / "res/run_band.zarr", mode="r")
    gt = truth()
    parts = []
    for t in [2, 12, 22, 32, 42, *range(52, 65)]:
        x, ids = s.read_correspondences(t)
        labels = np.load(root.parent / "motion_trials/stb" / f"{t:02}.npz")["0.03"]
        train = t < 50
        select = (ids >= 0).all(1) & (labels >= 0) & ((labels % 2 == 0) == train)
        match = gt["frame"] == t + 1
        target = (
            pd.DataFrame(gt["pos_mm"][match], index=gt["particle_id"][match])
            .loc[labels[select]]
            .values
        )
        assert np.all(np.linalg.norm(target - x[select], axis=1) <= 0.030001)
        pix = np.stack(
            [
                np.array([(z.x, z.y) for z in s.read_targets(c, t)])[ids[select, c]]
                for c in range(4)
            ],
            1,
        )
        parts.append((labels[select], np.full(len(target), t), target, pix))
    ids, t, y, uv = [np.concatenate(a) for a in zip(*parts)]
    order = np.lexsort((t, ids))
    ids, t, y, uv = [a[order] for a in (ids, t, y, uv)]
    train = t < 50
    test = ~train
    keep = [0, 2, 3]
    anchor = reconstruct(uv[:, keep], [cs[k] for k in keep], cp)
    ref = project_pixels(anchor, cs[1], cp)
    records = []
    for mode in ["clean", "depth"]:
        obs = uv.copy()
        if mode == "depth":
            obs[:, 1] += shift(y)
        d = obs[:, 1] - ref
        for name, space in [("raw", None), ("image", ref), ("volume", anchor)]:
            corrected = obs[test].copy()
            if space is not None:
                corrected[:, 1] -= polynomial(space[train], d[train], space[test])
            x = reconstruct(corrected, cs, cp)
            records.append(
                dict(
                    case=mode,
                    method=name,
                    train=train.sum(),
                    **metrics(x, y[test], ids[test], t[test]),
                )
            )
    out = pd.DataFrame(records)
    print(out.to_string(index=False))
    out.to_csv(root / "synthetic.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
