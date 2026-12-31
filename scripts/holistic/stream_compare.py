"""Paired sequential front-end benchmark against installed OpenPTV2."""

import sys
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
from openptv2.storage import RunStore

from .comparison import CASE, MANIFEST
from .metrics import _match
from .stream_peaks import Raster, points


def run(root):
    truth = pd.read_csv(MANIFEST)
    rows = []
    for seq in [0, 6, 7]:
        src = (
            root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
            if seq
            else CASE
        )
        pm = ParameterManager()
        pm.from_yaml(src / ("parameters_Run1.yaml" if seq else "parameters_band.yaml"))
        cp, _, _, _, tp, _, _ = py_start_proc_c(pm)
        size = pm.get_parameter("ptv").get(
            "highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE
        )
        mask = pm.get_parameter("masking")
        store = RunStore(
            src / ("res/run.zarr" if seq else "res/run_band.zarr"), mode="r"
        )

        def baseline(img, c):
            return target_recognition(detection_image(img, cp, size, mask), tp, c, cp)

        def stream(img, c):
            detector.push(img)
            data, dropped = detector.finish()
            assert dropped == 0
            return data

        detector = Raster(
            root / "peaks.so", *cp.get_image_size(), *([55, 15] if seq else [50, 20])
        )
        frames = range(53, 99) if seq else range(78, 91)
        for t in frames:
            if seq:
                _, ids = store.read_correspondences(t)
                ids = ids[(ids >= 0).all(1)]
            else:
                f = truth[truth.runtime_frame_0based == t]
            for c in range(4):
                path = (
                    src / f"img/cam{c}/{t:08d}.tif"
                    if seq
                    else CASE / f"img/cam{c + 1}/img{t:05d}.tif"
                )
                with Image.open(path) as im:
                    img = np.asarray(im).copy()
                img.flags.writeable = False
                funcs = [baseline, stream]
                if (t + c) % 2:
                    funcs.reverse()
                if t == frames.start and c == 0:
                    for func in funcs:
                        func(img, c)
                results = {}
                for func in funcs:
                    begin = perf_counter_ns()
                    data = func(img, c)
                    duration = (perf_counter_ns() - begin) / 1e6
                    results[func] = (data, duration)
                del img
                if seq:
                    ref = np.array([(p.x, p.y) for p in store.read_targets(c, t)])[
                        ids[:, c]
                    ]
                else:
                    k = f"cam{c + 1}_"
                    ref = f.loc[f[k + "rendered"] == 1, [k + "u", k + "v"]].values + 0.5
                for func, (data, ms) in results.items():
                    uv = (
                        points(data, seq != 0)
                        if func == stream
                        else np.array([(p.x, p.y) for p in data]).reshape(-1, 2)
                    )
                    lab = _match(uv, ref, 1.0)
                    ok = lab >= 0
                    err = np.linalg.norm(uv[ok] - ref[lab[ok]], axis=1)
                    rows.append(
                        dict(
                            seq=seq,
                            t=t,
                            c=c,
                            method=func.__name__,
                            ms=ms,
                            n=len(uv),
                            refs=len(ref),
                            hits=sum(ok),
                            median=np.median(err),
                        )
                    )
        df = pd.DataFrame(rows)
        df.to_csv(root / "paired.csv", index=False)
        for name, g in df[df.seq == seq].groupby("method"):
            times = g.groupby("t").ms.sum()
            print(
                seq,
                name,
                len(times),
                times.median(),
                times.quantile(0.95),
                g.n.mean(),
                g.hits.sum() / g.refs.sum(),
                g.hits.sum() / g.n.sum(),
                g["median"].median(),
                flush=True,
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
