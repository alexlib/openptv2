"""Spread of a particle's brightness between its camera views (each camera normalised by its own median):
max - min of ln(sumg) over the 4 views of every 4-camera point (docs/plans/archive/2026-11-29-hidden-partners-pairs-over-time.md).

    uv run python scripts/study_hidden_partners/view_brightness_spread.py RUN.zarr FIRST N [--linked]

e.g. a benchmark case (cases/CASE/res/run.zarr, frames 50 10) or a real run (res/run.zarr, any frames).
"""

import sys
from pathlib import Path

import numpy as np

from openptv2.storage import RunStore, find_existing_store


def spread(store_path, frames, linked_only=False):
    st = RunStore(find_existing_store(Path(store_path)) or store_path, mode="r")
    allg = {c: [] for c in range(4)}
    per = []
    for f in frames:
        _pos, ids = st.read_correspondences(f, raw=True)
        tg = [np.asarray(st.root[f"targets/cam_{c}/frame_{f:06d}"]) for c in range(4)]
        ok = (ids[:, :4] >= 0).all(1)
        if linked_only:
            prv, nxt, _ = st.read_linkage(f, "ptv_is")
            ok &= (np.asarray(prv) >= 0) & (np.asarray(nxt) >= 0)
        per.append((tg, ids[ok, :4]))
        for c in range(4):
            allg[c].append(np.log(np.maximum(tg[c][:, 6], 1)))
    med = [np.median(np.concatenate(allg[c])) for c in range(4)]
    out = []
    for tg, idx in per:
        lg = np.column_stack([np.log(np.maximum(tg[c][idx[:, c], 6], 1)) - med[c] for c in range(4)])
        out.append(lg.max(1) - lg.min(1))
    return np.concatenate(out)


if __name__ == "__main__":
    path, first, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    v = spread(path, range(first, first + n), "--linked" in sys.argv)
    q = np.percentile(v, [25, 50, 75, 90])
    print(f"n={len(v)}  spread quantiles 25/50/75/90 %: " + " ".join(f"{x:.2f}" for x in q)
          + "   within 0.6: {:.1%}  0.9: {:.1%}  1.2: {:.1%}".format(*(np.mean(v <= w) for w in (0.6, 0.9, 1.2))))
