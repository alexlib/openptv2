"""Separate endpoint identity errors shared by both orders from disputed ones."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .ghost_compete import allocate
from .ghost_trial import targets
from .metrics import _match
from .skip_track import track
from .symmetric_trial import catalogue


def run(root):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    gt = truth()
    rows = []
    for first, folder in [(78, "stereo_stb"), (13, "sym6_stb")]:
        store = RunStore(root.parent / folder / "stream.zarr", mode="r")
        frames = range(first, first + 13)
        uv = [targets(store, t) for t in frames]
        pos = [
            store.read_correspondences(t)[0] if (t - first) % 2 == 0 else None
            for t in frames
        ]
        groups = []
        for step, sym in [(1, False), (-1, False), (1, True)]:
            x = pos[::step]
            links, seen = track(
                x, uv[::step], cs, cp, 0.4, allocate, 0.5, True, symmetric=sym
            )
            groups.append(catalogue(x, links, seen, step)[1])
        f, b, s = groups
        labels = {}
        for t in range(0, 13, 2):
            m = gt["frame"] == first + t + 1
            idx = _match(x[t], gt["pos_mm"][m], 0.03)
            labels[t] = np.where(idx >= 0, gt["particle_id"][m][idx], -1)
        for name, keys in [
            ("both", f & b),
            ("one", f ^ b),
            ("selected", s),
            ("selected_one", s & (f ^ b)),
            ("new", s - (f | b)),
        ]:
            counts = dict(same=0, switch=0, unknown=0)
            for t, i, j, _ in keys:
                a, c = labels[t][i], labels[t + 2][j]
                counts[
                    "unknown" if min(a, c) < 0 else "same" if a == c else "switch"
                ] += 1
            rows.append(dict(first=first, subset=name, **counts))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(root / "identity.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
