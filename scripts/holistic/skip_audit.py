"""Build odd and even tracks independently, then predict omitted measurements."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.plugins.two_phase_tracking import TwoPhaseTracker, TwoPhaseTrackerConfig
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .motion_stereo import project
from .promotion_unique import links
from .stream_overlap import frames, groups
from .stream_stereo import exclusive


def bridges(x, radius):
    result = [[] for _ in x]
    for parity in (0, 1):
        cloud = x[parity::2]
        tracker = TwoPhaseTracker(
            TwoPhaseTrackerConfig(v_max=radius, max_gap=1, bidirectional=True)
        )
        for t, i, u, j in tracker.track_frames(cloud):
            if u == t + 1:
                result[2 * t + 1 + parity].append((i, j))
    return result


def votes(pred, targets, shift=0):
    ids = np.full(pred.shape[:2], -1, int)
    for c, data in enumerate(targets):
        i, j = exclusive(pred[:, c] + [shift, 0], data, 1.5).T
        ids[i, c] = j
    return ids


def run(root, seq):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    path = root / f"{seq}_all.zarr"
    s = RunStore(path, mode="r")
    x, ids = zip(*(s.read_correspondences(t) for t in range(1, 47)))
    gs = groups(path, 1)
    base = frames(gs, 1)
    subsets = {
        m: set(dict(links(base, frames(groups(root / f"{seq}_{m}.zarr", 1), 1))))
        for m in ["band", "strong"]
    }
    skipped = bridges(x, 1.3)
    records = {}
    for i, g in enumerate(gs):
        d = np.diff(g[:, 2:], axis=0)
        kink = np.linalg.norm(np.diff(d, axis=0), axis=1)
        for k, t in enumerate(g[1:, 1].astype(int) - 1):
            records[t, i] = [
                len(g),
                np.linalg.norm(d[k]),
                max(kink[max(0, k - 1) : k + 1]),
                0,
                0,
                0,
                0,
                0,
            ]
    rows = []
    indices = []
    for t, a in enumerate(base):
        dist, k = cKDTree(x[t]).query(a[:, 2:])
        assert dist.max() < 1e-7
        indices.append(dict(zip(a[:, 0].astype(int), k)))
    for t in range(1, 45):
        if not skipped[t]:
            rows.append([seq, t + 1, 0, 0, 0])
            continue
        a, b = np.array(skipped[t], int).T
        pred = project((x[t - 1][a] + x[t + 1][b]) / 2, cs, cp)
        uv = [
            np.asarray(s.root[f"targets/cam_{c}/frame_{t + 1:06d}"])[:, 1:3]
            for c in range(4)
        ]
        hits = votes(pred, uv)
        control = votes(pred, uv, 8)
        rows.append(
            [
                seq,
                t + 1,
                len(a),
                sum((hits >= 0).sum(1) >= 3),
                sum((control >= 0).sum(1) >= 3),
            ]
        )
        lookup = {(i, j): k for k, (i, j) in enumerate(zip(a, b))}
        for i in indices[t - 1].keys() & indices[t + 1].keys():
            k = lookup.get((indices[t - 1][i], indices[t + 1][i]))
            center = ids[t][indices[t][i]]
            exact = k is not None and ((hits[k] == center) & (center >= 0)).sum() >= 3
            loose = k is not None and (hits[k] >= 0).sum() >= 3
            dx = k is not None and (control[k] >= 0).sum() >= 3
            for key in [(t, i), (t + 1, i)]:
                state = records[key]
                for z, val in enumerate([True, k is not None, loose, exact, dx], 3):
                    state[z] += int(val)
    df = pd.DataFrame(
        [
            (*key, *v, key in subsets["band"], key in subsets["strong"])
            for key, v in records.items()
        ],
        columns=[
            "t",
            "segment",
            "length",
            "speed",
            "kink",
            "possible",
            "bridge",
            "loose",
            "exact",
            "shift",
            "band",
            "strong",
        ],
    )
    from .band_audit import audit

    flags = audit(root, seq, False, True)
    assert flags.keys() == records.keys()
    df[["rebuilt", "camera", "dx", "dy", "faint", "lx", "ly"]] = np.stack(
        [flags[k] for k in records]
    )
    df.insert(0, "seq", seq)
    return df, rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    tables = []
    stats = []
    for seq in [6, 7]:
        df, rows = run(root, seq)
        tables.append(df)
        stats.extend(rows)
    pd.concat(tables).to_csv(root / "skip.csv", index=False)
    pd.DataFrame(stats, columns=["seq", "t", "predicted", "supported", "shift"]).to_csv(
        root / "blind_time.csv", index=False
    )
