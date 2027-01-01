"""Rebuild stereo and tracks without one camera. Score the held view after tracking."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.plugins.two_phase_tracking import track_store
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .metrics import _match
from .stream_overlap import frames, groups
from .stream_peaks import points
from .stream_replay import capture
from .stream_stereo import exclusive, stereo, targets


def rebuild(root, seq, cam, first=53):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    cp, vp, cs, p = load_parameters(src / "parameters_Run1.yaml")
    path = root / f"blind{seq}_{cam}.zarr"
    ts = list(range(first, first + 46))
    if path.exists():
        raise FileExistsError(path)
    out = RunStore(path, mode="w")
    held = []
    for t, r in zip(ts, capture(src, ts), strict=True):
        held.append(r[cam])
        r[cam] = r[cam][:0]
        x, ids = stereo(r, cs, cp, vp, True)
        assert (ids[:, cam] < 0).all()
        keep = (ids >= 0).sum(1) == 3
        for c, a in enumerate(r):
            out.write_targets(c, t, targets(a))
        out.write_correspondences(t, x[keep], ids[keep])
    track_store(out, ts, dict(p["track"], bidirectional=True), cs, cp)
    return path, held, cs, cp


def audit(root, seq, cam):
    path, held, cs, cp = rebuild(root, seq, cam)
    blind = frames(groups(path))
    comparison = {
        m: frames(groups(folder / f"{seq}_{m}.zarr"))
        for m, folder in [
            ("confirm", root.parent / "stereo46"),
            ("all", root.parent / "stereo46"),
            ("motion", root),
            ("bright", root),
        ]
    }
    prev = {}
    rows = []
    for i, (a, b) in enumerate(zip(blind, held)):
        pred = project_pixels(a[:, 2:], cs[cam], cp)
        uv = points(b, True)
        support = np.zeros((len(a), 4), bool)
        for k, shift in enumerate([[0, 0], [8, 0], [0, 8]]):
            j, h = exclusive(pred + shift, uv, 1.5).T
            support[j, k] = True
            if k == 0:
                support[j, 3] = (b["flags"][h] & 4) == 0
        ids = []
        for ref in comparison.values():
            m = _match(a[:, 2:], ref[i][:, 2:], 0.1)
            ids.append(np.where(m >= 0, ref[i][m, 0], -1))
        now = {}
        for tid, hit, match in zip(a[:, 0], support, np.stack(ids, 1)):
            now[tid] = (hit, match)
            if tid in prev:
                old, idx = prev[tid]
                rows.append([*(old & hit), *((match >= 0) & (idx == match))])
        prev = now
    df = pd.DataFrame(rows, columns=["support", "dx", "dy", "weak", *comparison])
    results = []
    for label, mask in [
        ("blind", np.ones(len(df), bool)),
        ("extra", df["all"] & ~df.confirm),
        ("motion_only", df.motion & ~df.bright),
        ("bright_only", df.bright & ~df.motion),
    ]:
        g = df[mask]
        results.append(
            dict(seq=seq, held=cam, group=label, n=len(g), **g.sum().to_dict())
        )
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for c in [2, 0, 1, 3]:
        for seq in [6, 7]:
            rows.extend(audit(root, seq, c))
            pd.DataFrame(rows).to_csv(root / "blind.csv", index=False)
