"""Synthetic scoring after matching and tracking. No truth in detection or association."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.correspondences import match_frame_correspondences
from openptv2.plugins.two_phase_tracking import track_store
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .metrics import _match
from .stream_peaks import Raster
from .stream_replay import segments
from .stream_stereo import stereo, targets


def run(root, frames):
    root.mkdir()
    cp, vp, cs, params = load_parameters(CASE / "parameters_band.yaml")
    base = RunStore(CASE / "res/run_band.zarr", mode="r")
    d = Raster(root.parent / "loc_all/peaks.so", 1024, 1024, 50, 20)
    stores = {
        name: RunStore(root / f"{name}.zarr", mode="w")
        for name in ["baseline", "stream"]
    }
    stats = {name: [] for name in stores}
    for t in frames:
        rec = []
        for c in range(4):
            with Image.open(CASE / f"img/cam{c + 1}/img{t:05d}.tif") as im:
                d.push(np.asarray(im))
            data, lost = d.finish()
            assert not lost
            rec.append(data)
        for name, s in stores.items():
            if name == "baseline":
                arr = [base.read_targets(c, t) for c in range(4)]
                start = perf_counter()
                x, ids = match_frame_correspondences(arr, cp, cs, vp)
            else:
                start = perf_counter()
                x, ids = stereo(rec, cs, cp, vp, True, False)
                arr = [targets(a, False) for a in rec]
            ms = (perf_counter() - start) * 1000
            for c, a in enumerate(arr):
                s.write_targets(c, t, a)
            s.write_correspondences(t, x, ids)
            stats[name].append(ms)
            print(t, name, len(x), ms, flush=True)
    gt = truth()
    results = []
    for name, s in stores.items():
        start = perf_counter()
        links = track_store(
            s, frames, dict(params["track"], bidirectional=True), cs, cp
        )
        elapsed = perf_counter() - start
        chains = segments(links)
        labels = []
        total = 0
        prev = set()
        for t in frames:
            x, _ = s.read_correspondences(t)
            sel = gt["frame"] == t + 1
            m = _match(x, gt["pos_mm"][sel], 0.03)
            lab = np.where(m >= 0, gt["particle_id"][sel][m], -1)
            labels.append(lab)
            now = set(gt["particle_id"][sel])
            if t != frames[0]:
                total += len(now & prev)
            prev = now
        correct = n = 0
        for chain in chains:
            seq = np.array([labels[i][k] for i, k in chain])
            correct += sum((seq[:-1] >= 0) & (seq[:-1] == seq[1:]))
            n += len(seq) - 1
        results.append(
            dict(
                mode=name,
                frames=len(frames),
                links=n,
                correct=correct,
                possible=total,
                recall=correct / total,
                precision=correct / n,
                stereo_ms=np.median(stats[name]),
                track_ms=1000 * elapsed / len(frames),
            )
        )
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv(root / "truth.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), list(range(78, 91)))
