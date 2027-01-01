"""Per-frame one-to-one 3D matching to independently tracked OpenLPT links."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from openptv2.storage.linkage_blocks import BlockSet

from .jet_check import chains, lpt
from .metrics import _match


def groups(path, first=53, count=46):
    blocks = BlockSet(zarr.open_group(str(path), mode="r")["linkage/ptv_is"])
    parts = []
    prev = None
    for t in range(first, first + count):
        b = blocks.read(t)
        ids = np.arange(len(b["pos"])) + t * 1000000
        if parts:
            rows = np.flatnonzero(b["prev"] >= 0)
            src = b["prev"][rows]
            assert np.array_equal(prev[src], rows)
            ids[rows] = parts[-1][src, 0]
        prev = b["next"]
        parts.append(np.column_stack([ids, np.full(len(b["pos"]), t), b["pos"]]))
    return chains(np.vstack(parts))


def frames(gs, first=53):
    data = np.vstack(
        [np.column_stack([np.full(len(g), i), g[:, 1:]]) for i, g in enumerate(gs)]
    )
    return [data[data[:, 1] == t] for t in range(first, first + 46)]


def overlap(gs, ref, tol, shift=0):
    prev = {}
    hits = 0
    for a, b in zip(frames(gs), ref):
        idx = _match(a[:, 2:] + [shift, 0, 0], b[:, 2:], tol)
        now = {i: j for i, j in zip(a[idx >= 0, 0], b[idx[idx >= 0], 0])}
        hits += sum(prev.get(i) == j for i, j in now.items())
        prev = now
    return hits


def run(root):
    rows = []
    for seq in [6, 7]:
        p = root / f"lpt{seq}"
        a = lpt(p, 45)
        a[:, 1] += 52
        ref = chains(a[(a[:, 1] >= 53) & (a[:, 1] <= 98)])
        r = frames(ref)
        for mode in ["lpt", "baseline", "strong", "confirm", "all", "holistic"]:
            if mode == "lpt":
                gs = ref
            elif mode == "holistic":
                gs = groups(
                    root.parent
                    / "jet_cal"
                    / ("holistic" if seq == 6 else "holistic7")
                    / "res/run.zarr"
                )
            else:
                gs = groups(root / f"{seq}_{mode}.zarr")
            lengths = np.array([len(g) - 1 for g in gs])
            extent = np.array([np.linalg.norm(np.ptp(g[:, 2:], axis=0)) for g in gs])
            speed = np.concatenate(
                [np.linalg.norm(np.diff(g[:, 2:], axis=0), axis=1) for g in gs]
            )
            rows.append(
                dict(
                    seq=seq,
                    mode=mode,
                    links=lengths.sum(),
                    long=sum(lengths >= 19),
                    span_gt_05=lengths[extent > 0.5].sum(),
                    speed=np.median(speed),
                    common05=overlap(gs, r, 0.05),
                    common10=overlap(gs, r, 0.1),
                    common20=overlap(gs, r, 0.2),
                    shift=overlap(gs, r, 0.1, 1.0),
                )
            )
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    df.to_csv(root / "overlap.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
