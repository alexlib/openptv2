"""Four workers, one per camera. Hold only the current set during TIFF replay."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.config.parameter_manager import ParameterManager
from openptv2.pipeline.ptv import (
    DEFAULT_HIGHPASS_FILTER_SIZE,
    detection_image,
    py_start_proc_c,
)
from openptv2.segmentation import target_recognition

from .stream_peaks import Raster


def run(root):
    paired = pd.read_csv(root / "paired.csv")
    rows = []
    for seq in (6, 7):
        src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        pm = ParameterManager()
        pm.from_yaml(src / "parameters_Run1.yaml")
        cp, _, _, _, tp, _, _ = py_start_proc_c(pm)
        size = pm.get_parameter("ptv").get(
            "highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE
        )
        mask = pm.get_parameter("masking")
        detectors = [
            Raster(root / "peaks.so", *cp.get_image_size(), 55, 15, wide=True)
            for _ in range(4)
        ]

        def baseline(c, img):
            return target_recognition(detection_image(img, cp, size, mask), tp, c, cp)

        def stream(c, img):
            d = detectors[c]
            d.push(img)
            targets, n = d.finish()
            assert n == 0
            return targets

        with ThreadPoolExecutor(max_workers=4) as pool:
            for t in range(52, 99):
                imgs = []
                for c in range(4):
                    with Image.open(src / f"img/cam{c}/{t:08d}.tif") as im:
                        imgs.append(np.asarray(im))
                for func in [baseline, stream] if t % 2 else [stream, baseline]:
                    start = perf_counter_ns()
                    out = list(pool.map(func, range(4), imgs))
                    ms = (perf_counter_ns() - start) / 1e6
                    if t > 52:
                        ref = paired[
                            (paired.seq == seq)
                            & (paired.t == t)
                            & (paired.method == func.__name__)
                        ].sort_values("c")
                        assert [len(a) for a in out] == ref.n.tolist()
                        rows.append(
                            dict(
                                seq=seq,
                                t=t,
                                method=func.__name__,
                                ms=ms,
                                late=ms > 1000 / (100 if seq == 6 else 150),
                            )
                        )
                    del out
                del imgs
    df = pd.DataFrame(rows)
    df.to_csv(root / "parallel.csv", index=False)
    print(df.groupby(["seq", "method"]).ms.quantile([0.5, 0.95, 1]).unstack())
    print(df.groupby(["seq", "method"]).late.sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
