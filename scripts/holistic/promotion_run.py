"""Three-frame target-only promotion on paired jet sequences."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.plugins.two_phase_tracking import track_store
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .stream_motion import seeds, windows
from .stream_replay import capture, segments
from .stream_stereo import confirm, stereo, targets


def run(root, seq, mode, first=53):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    frames = list(range(first, first + 46))
    path = root / f"{seq}_{mode}.zarr"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    cp, vp, cs, p = load_parameters(src / "parameters_Run1.yaml")
    store = RunStore(path, mode="w")
    stats = []
    for t, win in zip(frames, windows(capture(src, frames)), strict=True):
        begin = perf_counter()
        records = seeds(win, mode)
        search = perf_counter()
        x, ids = stereo(records, cs, cp, vp)
        ids = confirm(x, ids, records, cs, cp)
        stop = perf_counter()
        stats.append(
            [
                search - begin,
                stop - search,
                sum(np.count_nonzero(d["flags"] & 4) for d in records),
                len(x),
            ]
        )
        for c, data in enumerate(records):
            store.write_targets(c, t, targets(data))
        store.write_correspondences(t, x, ids)
    links = track_store(store, frames, dict(p["track"], bidirectional=True), cs, cp)
    wall = perf_counter() - start
    chains = segments(links)
    cost, stereo_ms, n, count = np.array(stats).mean(0)
    return dict(
        seq=seq,
        mode=mode,
        seconds=wall,
        decision_ms=1000 * cost,
        stereo_ms=1000 * stereo_ms,
        seeds=n / 4,
        points=count,
        links=sum(len(g) - 1 for g in chains),
        long=sum(len(g) >= 20 for g in chains),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    results = []
    for seq in [6, 7]:
        for mode in ["motion", "bright"] if seq == 6 else ["bright", "motion"]:
            results.append(run(root, seq, mode))
            print(results[-1], flush=True)
            pd.DataFrame(results).to_csv(root / "promotion.csv", index=False)
