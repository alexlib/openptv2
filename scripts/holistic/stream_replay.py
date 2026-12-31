"""Replay from compact camera records. Use an empty output folder."""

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

from .stream_peaks import Raster
from .stream_stereo import confirm, stereo, targets


def capture(src, frames):
    d = Raster(src.parent.parent / "loc_all/peaks.so", 2304, 1720, 55, 15, wide=True)
    for t in frames:
        records = []
        for c in range(4):
            with Image.open(src / f"img/cam{c}/{t:08d}.tif") as im:
                d.push(np.asarray(im))
            data, dropped = d.finish()
            assert not dropped
            records.append(data)
        yield records


def segments(links):
    nxt = {(t, i): (u, j) for t, i, u, j in links if u == t + 1}
    starts = set(nxt) - set(nxt.values())
    good = []
    for p in starts:
        chain = [p]
        while p in nxt:
            p = nxt[p]
            chain.append(p)
        if len(chain) >= 5:
            good.append(chain)
    return good


def run(root, seq, frames):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    cp, vp, cs, params = load_parameters(src / "parameters_Run1.yaml")
    base = RunStore(src / "res/run.zarr", mode="r")
    modes = ["baseline", "strong", "confirm", "all"]
    stores = {k: RunStore(root / f"{seq}_{k}.zarr", mode="w") for k in modes}
    stats = {k: [] for k in modes}
    for t, rec in zip(frames, capture(src, frames)):
        orig = [base.read_targets(c, t) for c in range(4)]
        full = [targets(a) for a in rec]
        seed_x = seed_ids = None
        strong_ms = 0.0
        for mode in modes:
            start = perf_counter()
            if mode == "baseline":
                x, ids = match_frame_correspondences(orig, cp, cs, vp)
            elif mode == "confirm":
                x = seed_x
                ids = confirm(seed_x, seed_ids, rec, cs, cp)
            else:
                x, ids = stereo(rec, cs, cp, vp, mode == "all")
            elapsed = 1000 * (perf_counter() - start)
            if mode == "strong":
                seed_x, seed_ids = x, ids
                strong_ms = elapsed
            if mode == "confirm":
                elapsed += strong_ms
            for c, a in enumerate(orig if mode == "baseline" else full):
                stores[mode].write_targets(c, t, a)
            stores[mode].write_correspondences(t, x, ids)
            stats[mode].append((len(x), (ids >= 0).all(1).sum(), elapsed))
        if t == frames[0]:
            print("initial", stats, flush=True)
    rows = []
    for mode, store in stores.items():
        start = perf_counter()
        links = track_store(
            store, frames, dict(params["track"], bidirectional=True), cs, cp
        )
        ms = 1000 * (perf_counter() - start) / len(frames)
        chains = segments(links)
        n, q, dt = np.array(stats[mode]).T
        rows.append(
            dict(
                seq=seq,
                mode=mode,
                frames=len(frames),
                points=n.sum(),
                quad=q.sum(),
                stereo=np.median(dt),
                p95=np.percentile(dt, 95),
                track_ms=ms,
                links=sum(len(g) - 1 for g in chains),
                long=sum(len(g) >= 20 for g in chains),
            )
        )
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False), flush=True)
    df.to_csv(root / f"seq{seq}.csv", index=False)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    for seq in [6, 7]:
        run(root, seq, list(range(53, int(sys.argv[2]) + 1)))
