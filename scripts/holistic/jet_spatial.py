"""Residual calibration vs particle motion on the recorded four-camera jet."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from openptv2.recorrespond import load_parameters
from openptv2.selfcal import triangulate_pixels
from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet


def pair(xy, model):
    cp, vp, cs = model

    def tri(k):
        a = xy.copy()
        a[:, k] = np.nan
        return triangulate_pixels(a, cs, cp, vp)

    return tri([0, 3]) - tri([1, 2])


def moments(img, uv):
    x, y = np.floor(uv).astype(int).T
    dy, dx = np.mgrid[-12:13, -12:13]
    crop = img[y[:, None, None] + dy, x[:, None, None] + dx].astype(float)
    r = dy**2 + dx**2
    bg = np.median(crop[:, r > 110], axis=1)
    signal = crop - bg[:, None, None]
    peak = signal[:, r < 25].max(axis=1)

    def measure(threshold):
        weights = np.maximum(signal - threshold[:, None, None], 0) * (r <= 100)
        return (
            np.stack([x + 0.5, y + 0.5], 1)
            + np.stack([(weights * a).sum((1, 2)) for a in [dx, dy]], 1)
            / np.maximum(weights.sum((1, 2)), 1)[:, None]
        )

    return np.c_[
        measure(peak * 0.15),
        measure(peak * 0.6),
        peak,
        (crop[:, r <= 100] >= 254).sum(1),
    ]


def collect(root, seq):
    p = root / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    s = RunStore(p / "res/run.zarr", mode="r")
    blocks = BlockSet(s.root["linkage/ptv_is"])
    out = []
    for t in range(2, 100):
        x, ids = s.read_correspondences(t)
        b = blocks.read(t)
        assert np.allclose(x, b["pos"])
        m = (ids >= 0).all(1) & (b["prev"] >= 0) & (b["next"] >= 0)
        xy = np.stack(
            [
                np.array([(z.x, z.y) for z in s.read_targets(i, t)])[ids[m, i]]
                for i in range(4)
            ],
            1,
        )
        ok = ((xy >= 13) & (xy < [2291, 1707])).all((1, 2))
        xy = xy[ok]
        m[m] = ok
        v = (
            blocks.read(t + 1)["pos"][b["next"][m]]
            - blocks.read(t - 1)["pos"][b["prev"][m]]
        ) / 2
        crops = np.stack(
            [
                moments(np.asarray(Image.open(p / f"img/cam{i}/{t:08d}.tif")), xy[:, i])
                for i in range(4)
            ],
            1,
        )
        out.append(
            dict(
                t=np.full(len(xy), t),
                id=b["trajid"][m],
                x=x[m],
                v=v,
                xy=xy,
                low=crops[:, :, :2],
                high=crops[:, :, 2:4],
                peak=crops[:, :, 4],
                sat=crops[:, :, 5],
            )
        )
    data = {k: np.concatenate([a[k] for a in out]) for k in out[0]}
    model = load_parameters(p / "parameters_Run1.yaml")[:3]
    for key in ["xy", "low", "high"]:
        data["d" + key] = pair(data[key], model)
    np.savez(root / f"jet_spatial/data{seq}.npz", **data)


if __name__ == "__main__":
    for seq in [6, 7]:
        collect(Path(sys.argv[1]).resolve(), seq)
