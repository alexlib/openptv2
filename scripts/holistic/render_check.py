"""Oracle-only image formation check on development frames of test_STB."""

import json

import numpy as np
import pandas as pd
import tifffile

from .comparison import CASE, MANIFEST


def render(uv, shape):
    y, x = np.mgrid[-2:3, -2:3].reshape(2, -1)
    dx, dy = uv.T[:, :, None]
    i, j = np.floor(dx).astype(int) + x, np.floor(dy).astype(int) + y
    valid = (i >= 0) & (i < shape[1]) & (j >= 0) & (j < shape[0])
    values = (125 * np.exp(-0.65 * ((i - dx) ** 2 + (j - dy) ** 2)))[valid]
    ij = (j[valid], i[valid])
    peak = np.zeros(shape)
    summed = np.zeros(shape)
    hits = np.zeros(shape, int)
    np.maximum.at(peak, ij, values)
    np.add.at(summed, ij, values)
    np.add.at(hits, ij, values >= 1)
    return peak.astype(int), np.clip(summed, 0, 255).astype(int), hits >= 2


def check():
    table = pd.read_csv(
        MANIFEST,
        usecols=lambda s: s.endswith(("_u", "_v")) or s == "runtime_frame_0based",
    )
    n = 0
    costs = np.zeros((2, 3), dtype=np.int64)
    for t in (0, 24, 49):
        for i in range(1, 5):
            image = tifffile.imread(CASE / "img" / f"cam{i}" / f"img{t:05d}.tif")
            uv = table.loc[
                table.runtime_frame_0based == t, [f"cam{i}_u", f"cam{i}_v"]
            ].to_numpy()
            peak, summed, shared = render(uv, image.shape)
            n += shared.sum()
            for k, pred in enumerate((peak, summed)):
                error = pred - image
                costs[k] += [
                    np.count_nonzero(error),
                    np.abs(error[shared]).sum(),
                    (error[shared] ** 2).sum(),
                ]
    return dict(
        frames=[0, 24, 49],
        cameras=4,
        shared_pixels=int(n),
        models={
            name: dict(
                different_pixels=int(a),
                shared_mae=float(b / n),
                shared_rmse=float((c / n) ** 0.5),
            )
            for name, (a, b, c) in zip(["max", "sum"], costs)
        },
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
