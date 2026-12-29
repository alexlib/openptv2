"""Estimate conditional pixel corrections from early frames, test late windows."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .reassign_pixels import peak
from .temporal_pixels import evidence, paths


def fit(uv, delta):
    # Modal displacement followed by a gated least-squares affine estimate.
    bins, count = np.unique(np.rint(delta / 4).astype(int), axis=0, return_counts=True)
    seed = 4 * bins[count.argmax()]
    mask = np.linalg.norm(delta - seed, axis=1) < 7
    shift = np.median(delta[mask], axis=0)
    design = np.c_[uv, np.ones(len(uv))]
    for tol in (4.0, 3.0, 2.0):
        coef = np.linalg.lstsq(design[mask], delta[mask], rcond=None)[0]
        mask = np.linalg.norm(delta - design @ coef, axis=1) < tol
    return shift, coef, mask.sum()


def run(root, seq):
    src = root.parent / "jet_dec28" / ("hp1" if seq == 1 else "seq2") / "r0"
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    store = RunStore(src / "res/run.zarr", mode="r")

    @lru_cache(maxsize=16)
    def img(t):
        with Image.open(src / "img" / "cam1" / f"{t:08}.tif") as im:
            return np.asarray(im)

    @lru_cache(maxsize=16)
    def targets(t):
        return np.array([(z.x, z.y) for z in store.read_targets(1, t)])

    data = pd.read_csv(root / f"paths{seq}.csv")
    a = data.query('kind=="moving" and usable and complete and c==1')
    u = []
    d = []
    for t, g in a.query("t<=48 and shared==2").groupby("t"):
        xy = g[["u", "v"]].values
        pts = targets(t)
        u.append(np.repeat(xy, len(pts), axis=0))
        d.append((pts[None] - xy[:, None]).reshape(-1, 2))
    shift, coef, count = fit(np.vstack(u), np.vstack(d))
    print(seq, shift, coef, count, flush=True)
    np.savetxt(
        root / f"offset{seq}.csv",
        np.vstack([shift, coef]),
        delimiter=",",
        header="du,dv",
    )
    results = []
    for r in a.query("t>=53").itertuples():
        base, _ = store.read_correspondences(r.t)
        offsets = np.arange(-2, 3)[:, None] * np.array([r.Vx, r.Vy, r.Vz])
        new = project_pixels(np.array([r.X, r.Y, r.Z]) + offsets, cs[1], cp)
        old = project_pixels(base[r.original] + offsets, cs[1], cp)
        for name, correction in [
            ("original", np.zeros((3, 2))),
            ("shift", np.vstack((np.zeros((2, 2)), shift))),
            ("affine", coef),
        ]:
            p = new + np.c_[new, np.ones(5)] @ correction
            old_path = old + np.c_[old, np.ones(5)] @ correction
            dist = cKDTree(targets(r.t)).query(p[2])[0]
            for kind, path in paths(p, old_path).items():
                values = np.array(
                    [peak(img(r.t + k - 2), *point) for k, point in enumerate(path)]
                )
                results.append(
                    dict(
                        seq=seq,
                        t=r.t,
                        original=r.original,
                        shared=r.shared,
                        model=name,
                        kind=kind,
                        dist=dist,
                        u=p[2, 0],
                        v=p[2, 1],
                        **evidence(values),
                    )
                )
    df = pd.DataFrame(results)
    df.to_csv(root / f"alignment{seq}.csv", index=False)
    print(
        df[df.kind == "moving"]
        .groupby(["model", "shared"])
        .agg(
            n=("t", "size"),
            median=("dist", "median"),
            complete=("complete", "sum"),
            center=("center", "sum"),
            passed=("passed", "sum"),
        )
    )


if __name__ == "__main__":
    for i in (1, 2):
        run(Path(sys.argv[1]).resolve(), i)
