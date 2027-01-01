"""One-pass sidecar benchmark. Discard pixels after measuring each frame."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from openptv2.storage import RunStore

from .stream_peaks import Raster, points


def signal(image, rec):
    # 7x7 central patch with a local border background, evaluated only at peaks.
    x = np.clip(rec["u"].astype(int) // 256, 3, image.shape[1] - 4)
    y = np.clip(rec["v"].astype(int) // 256, 3, image.shape[0] - 4)
    patch = image[
        y[:, None, None] + np.arange(-3, 4)[None, :, None],
        x[:, None, None] + np.arange(-3, 4)[None, None, :],
    ].astype(float)
    bg = np.median(patch[:, [0, 0, 6, 6], [0, 6, 0, 6]], axis=1)
    w = np.maximum(patch - bg[:, None, None], 0)
    flux = w.sum((1, 2))
    return flux.astype(np.uint16)


def run(root, seq, first, folder):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    detect = Raster(root.parent / "loc_all/peaks.so", 2304, 1720, 55, 15, wide=True)
    store = RunStore(root.parent / folder / f"{seq}_all.zarr", mode="r")
    for t in range(first, first + 45):
        for c in range(4):
            with Image.open(src / f"img/cam{c}/{t:08d}.tif") as im:
                image = np.asarray(im)
            detect.push(image)
            targets, lost = detect.finish()
            assert not lost
            d = np.asarray(store.root[f"targets/cam_{c}/frame_{t:06d}"])
            np.testing.assert_array_equal(points(targets, True), d[:, 1:3])
            np.save(root / f"{seq}_{t}_{c}.npy", signal(image, targets))
            del image
        print(seq, t, flush=True)


if __name__ == "__main__":
    for first, folder in [(1, "band46"), (53, "stereo46")]:
        for seq in (6, 7):
            run(Path(sys.argv[1]).resolve(), seq, first, folder)
