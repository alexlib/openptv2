"""Test weak observations unused by strong-only stereo and tracking."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .metrics import _match
from .stream_overlap import frames, groups
from .stream_peaks import points
from .stream_replay import capture
from .stream_stereo import exclusive


def run(root):
    rows = []
    for seq in [6, 7]:
        src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
        base = frames(groups(root / f"{seq}_baseline.zarr"))
        path = root / f"{seq}_strong.zarr"
        s = RunStore(path, mode="r")
        alt = frames(groups(path))
        prev = {}
        store = RunStore(root / f"{seq}_confirm.zarr", mode="r")
        records = capture(src, range(53, 99))
        for t, (a, b) in enumerate(zip(alt, base), 53):
            x, ids = s.read_correspondences(t)
            _, added = store.read_correspondences(t)
            batch = next(records)
            dist, ix = cKDTree(x).query(a[:, 2:])
            assert dist.max() < 1e-7
            idx = _match(a[:, 2:], b[:, 2:], 0.1)
            now = {}
            for c in range(4):
                j = np.flatnonzero((ids[:, c] < 0) & ((ids >= 0).sum(1) == 3))
                if not len(j):
                    continue
                # Only originally weak records are eligible for this check.
                data = batch[c]
                weak = points(data[(data["flags"] & 4) == 0], True)
                pred = project_pixels(x[j], cs[c], cp)
                support = np.zeros((len(x), 3), bool)
                for k, shift in enumerate([[0, 0], [8, 0], [0, 8]]):
                    keep, _ = exclusive(pred + shift, weak, 1.5).T
                    support[j[keep], k] = True
                assert np.array_equal(support[j, 0], added[j, c] >= 0)
                mask = np.isin(ix, j)
                for i in np.flatnonzero(mask):
                    track = a[i, 0]
                    other = b[idx[i], 0] if idx[i] >= 0 else -1
                    now[track] = (other, c, support[ix[i]])
                    if track in prev and prev[track][1] == c:
                        earlier, _, hit = prev[track]
                        rows.append(
                            (
                                seq,
                                other >= 0 and other == earlier,
                                *(hit & support[ix[i]]),
                            )
                        )
            prev = now
    df = pd.DataFrame(rows, columns=["seq", "common", "confirmed", "dx", "dy"])
    summary = df.groupby(["seq", "common"]).agg(
        eligible=("confirmed", "size"),
        confirmed=("confirmed", "sum"),
        dx=("dx", "sum"),
        dy=("dy", "sum"),
    )
    print(summary)
    summary.to_csv(root / "support.csv")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
