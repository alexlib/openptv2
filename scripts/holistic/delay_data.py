"""Extend stored windows by six frames on either side for the separation audit."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE
from .stream_peaks import Raster
from .stream_stereo import stereo, targets

WINDOWS = {13: "sym6_stb", 39: "flank7_stb", 78: "stereo_stb"}


def extend(root):
    frames = [
        t
        for first in WINDOWS
        for t in list(range(first - 6, first)) + list(range(first + 13, first + 19))
    ]
    build(root, root / "extra.zarr", frames)


def build(root, path, frames):
    cp, vp, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    detector = Raster(root.parent / "loc_all/peaks.so", 1024, 1024, 50, 20)
    if path.exists():
        raise FileExistsError(path)
    s = RunStore(path, mode="w")
    for t in frames:
        rec = []
        for c in range(4):
            with Image.open(CASE / f"img/cam{c + 1}/img{t:05d}.tif") as im:
                detector.push(np.asarray(im))
            data, lost = detector.finish()
            assert not lost
            rec.append(data)
            s.write_targets(c, t, targets(data, False))
        x, ids = stereo(rec, cs, cp, vp, True, False)
        s.write_correspondences(t, x, ids)
        print(t, len(x), flush=True)


if __name__ == "__main__":
    extend(Path(sys.argv[1]).resolve())
