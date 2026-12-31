"""Estimate camera prediction residuals on different tracks and time blocks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.loco import observation_rays, project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .jet_check import read
from .motion_stereo import jacobian, project

XYZ = ["x", "y", "z"]
UV = ["u", "v"]
D = ["du", "dv"]


def reconstruct(uv, cams, cp):
    # Start with closest refracted rays, excluding the evaluated camera throughout.
    rays = [observation_rays(uv[:, i], c, cp) for i, c in enumerate(cams)]
    origin, direction = [np.stack(v, 1) for v in zip(*rays)]
    proj = np.eye(3) - direction[:, :, :, None] * direction[:, :, None, :]
    x = np.linalg.solve(proj.sum(1), (proj @ origin[:, :, :, None]).sum(1))[:, :, 0]
    for _ in range(2):
        j = jacobian(x, cams, cp).reshape(len(x), -1, 3)
        error = (uv - project(x, cams, cp)).reshape(len(x), -1, 1)
        x += (np.linalg.pinv(j) @ error)[:, :, 0]
    return x


def extract(src):
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    store = RunStore(src / "res/run.zarr", mode="r")
    links = read(src)
    rows = []
    for t in range(1, 101):
        x, ids = store.read_correspondences(t)
        block = links[links[:, 1] == t]
        dist, idx = cKDTree(x).query(block[:, 2:])
        assert dist.max() < 1e-6 and len(set(idx)) == len(x)
        mask = (block[:, 0] >= 0) & ((ids[idx] >= 0).all(1))
        if not mask.any():
            continue
        uv = np.stack(
            [
                np.array([(z.x, z.y) for z in store.read_targets(c, t)])[
                    ids[idx[mask], c]
                ]
                for c in range(4)
            ],
            1,
        )
        rows.append((block[mask, :2], uv))
    keys, uv = [np.concatenate(part) for part in zip(*rows)]
    result = []
    for c in range(4):
        keep = [i for i in range(4) if i != c]
        x = reconstruct(uv[:, keep], [cs[i] for i in keep], cp)
        p = project_pixels(x, cs[c], cp)
        result.append(
            pd.DataFrame(
                np.c_[keys, x, p, uv[:, c] - p], columns=["track", "t", *XYZ, *UV, *D]
            ).assign(cam=c)
        )
    return pd.concat(result, ignore_index=True)


def basis(a):
    return np.column_stack(
        [
            np.ones(len(a)),
            a,
            *[a[:, j] * a[:, i] for i in range(a.shape[1]) for j in range(i + 1)],
        ]
    )


def polynomial(x, d, query):
    mean = x.mean(0)
    scale = x.std(0).clip(min=1e-6)
    a = basis((x - mean) / scale)
    b = basis((query - mean) / scale)
    w = np.ones(len(d))
    for _ in range(4):
        reg = np.eye(a.shape[1]) * 0.003 * len(a)
        reg[0, 0] = 0
        coef = np.linalg.solve(a.T @ (w[:, None] * a) + reg, a.T @ (w[:, None] * d))
        w = 1 / np.maximum(1, np.linalg.norm(d - a @ coef, axis=1) / 0.6)
    return b @ coef


def models(train, test):
    assert not set(train.track) & set(test.track)
    d = train[D].values
    ref = train[XYZ].values
    pos = test[XYZ].values
    dist, ix = cKDTree(ref).query(pos, k=min(32, len(ref)))
    weights = 1 / (1 + dist**2)
    local = (weights[:, :, None] * d[ix]).sum(1) / weights.sum(1)[:, None]
    return dict(
        raw=np.zeros((len(test), 2)),
        constant=np.tile(np.median(d, axis=0), (len(test), 1)),
        image=polynomial(train[UV].values, d, test[UV].values),
        volume=polynomial(ref, d, pos),
        local=local,
    )


def split(df):
    a = df[df.t <= 48]
    b = df[(df.t >= 53) & ~df.track.isin(a.track)]
    return a, b


def run(root):
    root.mkdir(exist_ok=True)
    jets = {}
    records = []
    for seq, folder in [(6, "conventional"), (7, "sequence7")]:
        file = root / f"jet{seq}.csv"
        if not file.exists():
            extract(root.parent / "jet_cal" / folder).to_csv(file, index=False)
        jets[seq] = pd.read_csv(file)
        for c, g in jets[seq].groupby("cam"):
            train, test = split(g)
            print(
                seq,
                c,
                len(train),
                len(test),
                train.track.nunique(),
                test.track.nunique(),
                flush=True,
            )
            for name, pred in models(train, test).items():
                err = np.linalg.norm(test[D].values - pred, axis=1)
                records.append(
                    pd.DataFrame(
                        dict(
                            seq=seq,
                            cam=c,
                            track=test.track,
                            t=test.t,
                            method=name,
                            error=err,
                        )
                    )
                )
    out = pd.concat(records, ignore_index=True)
    out.to_csv(root / "errors.csv", index=False)
    print(out.groupby(["seq", "cam", "method"]).error.median().unstack().round(3))
    print(out.groupby(["seq", "method"]).error.quantile([0.5, 0.9]).unstack().round(3))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
