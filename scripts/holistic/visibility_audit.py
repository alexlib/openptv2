"""Post-score only. Use manifest coordinates solely for diagnostic stratification.
Run python -m scripts.holistic.visibility_audit /path/to/ConvergeTrack
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import comparison as c
from .extend import extend
from .metrics import _match


def visibility(uv, rendered):
    """Nearest other rendered centre for each rendered particle in each view."""
    gap = np.zeros(rendered.shape)
    for cam, mask in enumerate(rendered.T):
        points = uv[mask, cam]
        gap[mask, cam] = cKDTree(points).query(points, k=2)[0][:, 1]
    return gap


def classify(ids):
    """Link status 0 missing, 1 matched endpoints but disconnected, 2 correct."""
    a, b = ids[:-1], ids[1:]
    return np.where((a < 0) | (b < 0), 0, 1 + (a == b).astype(int))


def audit(folder):
    base = c.stored(c.CASE / "res/run_band_holistic.zarr")
    lpt = c.lpt(folder)
    frames = {
        name: c._window(data)
        for name, data in [
            ("band", c.stored(c.CASE / "res/run_band.zarr")),
            ("holistic", base),
            ("extended", extend(base)),
            ("OpenLPT", lpt),
        ]
    }
    tab = pd.read_csv(c.MANIFEST)
    gaps = []
    samples = {k: [] for k in frames}
    for t in range(50, 100):
        d = tab[tab.runtime_frame_0based == t].sort_values("track_id")
        assert np.array_equal(d.track_id, np.arange(1, 12501))
        xyz = c._world(d[["x", "y", "z"]].to_numpy())
        uv = (
            d[[f"cam{i}_{axis}" for i in range(1, 5) for axis in "uv"]]
            .to_numpy()
            .reshape(-1, 4, 2)
        )
        mask = d[[f"cam{i}_rendered" for i in range(1, 5)]].to_numpy(bool)
        gaps.append(visibility(uv, mask))
        for k, series in frames.items():
            track, pos = series[t + 1]
            ix = _match(pos, xyz, 0.03)
            ids = np.full(len(d), -1, int)
            ids[ix[ix >= 0]] = track[ix >= 0]
            samples[k].append(ids)
    state = {k: classify(np.array(v)) for k, v in samples.items()}
    out = {}
    for radius in [2, 3, 4]:
        n = (np.array(gaps) > radius).sum(axis=2)
        support = np.minimum(n[1:], n[:-1])
        groups = []
        for i in range(5):
            sel = support == i
            row = {"views": i, "links": int(sel.sum())}
            for k, a in state.items():
                row[k] = np.bincount(a[sel], minlength=3).tolist()
            for left, right in [("holistic", "extended"), ("extended", "OpenLPT")]:
                a, b = state[left] == 2, state[right] == 2
                row[left + "_only_vs_" + right] = int((sel & a & ~b).sum())
                row[right + "_only_vs_" + left] = int((sel & ~a & b).sum())
            groups.append(row)
        out[str(radius)] = groups
    return dict(counts=["missing_endpoint", "broken", "correct"], radius_px=out)


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), indent=2))
