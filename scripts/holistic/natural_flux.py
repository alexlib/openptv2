"""Replay synthetic images through the unchanged peak detector for flux only."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from openptv2.storage import RunStore

from .compact_signal import signal
from .comparison import CASE
from .link_ledger import BLOCKS
from .stream_peaks import Raster, points

EXTRA = {52: 7, 72: 5, 91: 9}


def run(root):
    detector = Raster(root.parent / "loc_all/peaks.so", 1024, 1024, 50, 20)
    for first, folder in {**BLOCKS, **dict.fromkeys(EXTRA, "geo14")}.items():
        store = RunStore(root.parent / folder / "stream.zarr", mode="r")
        for t in range(first, first + EXTRA.get(first, 13)):
            for c in range(4):
                with Image.open(CASE / f"img/cam{c + 1}/img{t:05d}.tif") as im:
                    image = np.asarray(im)
                detector.push(image)
                rec, lost = detector.finish()
                assert not lost
                table = np.asarray(store.root[f"targets/cam_{c}/frame_{t:06d}"])
                np.testing.assert_array_equal(points(rec, False), table[:, 1:3])
                np.save(root / f"0_{t}_{c}.npy", signal(image, rec))
                del image
        print(first, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
