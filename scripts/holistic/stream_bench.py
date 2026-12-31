"""Sequential TIFF replay. Score on targets alone after dropping the input frame."""

import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from PIL import Image

from .comparison import CASE, MANIFEST
from .metrics import _match
from .stream_peaks import Raster, points
from .volume_field import UV, D


def run(root):
    gt = pd.read_csv(MANIFEST)
    weak = pd.read_csv(root.parent / "volume_trials/faint.csv").merge(
        pd.read_csv(root.parent / "volume_trials/windows.csv").query("cam==2")[
            ["seq", "track", "t", *UV]
        ],
        on=["seq", "track", "t"],
        validate="one_to_one",
    )
    results = []
    for seq in [0, 6, 7]:
        src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        w, h = (2304, 1720) if seq else (1024, 1024)
        for minimum, contrast in [(55, 15), (65, 24)] if seq else [(50, 20)]:
            detector = Raster(root / "peaks.so", w, h, minimum, contrast)
            counts = []
            elapsed = []
            drops = 0
            errors = [[], []]
            total = 0
            shifted = np.zeros((2, 2), int)
            for t in range(53, 99) if seq else range(78, 91):
                frame = (
                    gt[gt.runtime_frame_0based == t]
                    if not seq
                    else weak[(weak.seq == seq) & (weak.t == t)]
                )
                for c in range(4):
                    path = (
                        src / f"img/cam{c}/{t:08d}.tif"
                        if seq
                        else CASE / f"img/cam{c + 1}/img{t:05d}.tif"
                    )
                    with Image.open(path) as f:
                        img = np.asarray(f)
                    begin = perf_counter_ns()
                    detector.push(img)
                    data, overflow = detector.finish()
                    elapsed.append((perf_counter_ns() - begin) / 1e6)
                    del img
                    drops += overflow
                    counts.append(len(data))
                    if seq and c != 2:
                        continue
                    if seq:
                        truth = frame[UV].values + frame[D].values
                    else:
                        k = f"cam{c + 1}_"
                        truth = (
                            frame.loc[
                                frame[k + "rendered"] == 1, [k + "u", k + "v"]
                            ].values
                            + 0.5
                        )
                    total += len(truth)
                    for i in [0, 1]:
                        uv = points(data, i)
                        if seq:
                            for axis, shift in enumerate([[8, 0], [0, 8]]):
                                shifted[i, axis] += (
                                    _match(uv, truth + shift, 1.0) >= 0
                                ).sum()
                        labels = _match(uv, truth, 1.0)
                        ok = labels >= 0
                        errors[i].extend(
                            np.linalg.norm(uv[ok] - truth[labels[ok]], axis=1)
                        )
            sets = np.array(elapsed).reshape(-1, 4).sum(1)
            for i, err in enumerate(errors):
                results.append(
                    dict(
                        seq=seq,
                        minimum=minimum,
                        contrast=contrast,
                        center=["peak", "centroid"][i],
                        images=len(counts),
                        avg_targets=np.mean(counts),
                        max_targets=max(counts),
                        drops=drops,
                        bytes_fraction=16 * np.mean(counts) / (w * h),
                        ms=np.median(elapsed),
                        ms95=np.percentile(elapsed, 95),
                        set50=np.median(sets),
                        set95=np.percentile(sets, 95),
                        setmax=max(sets),
                        late=sum(sets > 1000 / (100 if seq == 6 else 150))
                        if seq
                        else None,
                        dx=shifted[i, 0] if seq else None,
                        dy=shifted[i, 1] if seq else None,
                        references=total,
                        hits=len(err),
                        coverage=len(err) / total,
                        precision=len(err) / sum(counts) if not seq else np.nan,
                        median=np.median(err),
                        p90=np.percentile(err, 90),
                    )
                )
            print(
                pd.DataFrame(results[-2:]).round(4).to_string(index=False), flush=True
            )
            pd.DataFrame(results).to_csv(root / "stream.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
