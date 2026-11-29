"""How far do the links of a finished run deviate from their neighbours?  Advice for ``track.vfc_gate``.

For every link (frame t to t+1) the displacement is compared with the median displacement of the other links within
``--radius`` mm (the "consensus" of the neighbourhood, as in two_phase's spatial consensus). The deviation is the length
of the difference, in mm per frame. A real link deviates by the position noise and the flow gradient; a wrong link or a
ghost deviates more. The gate removes candidates above the value you give it, so the percentiles show what it would cost:

    uv run python scripts/vfc_gate_advice.py RUN_FOLDER [--first 1] [--last 100] [--radius 10] [--linkage ptv_is]

RUN_FOLDER holds res/run.zarr with a finished tracking (linkage). Reads only. See docs/recipes/accuracy-spatial-consensus.md.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from openptv2.storage import RunStore, find_existing_store


def deviations(store: RunStore, frames, linkage="ptv_is", radius=10.0, min_neighbours=3):
    """Per link: the step length and the deviation of its displacement from the neighbours' median displacement."""
    steps, devs = [], []
    for f in frames:
        try:
            _prev, nxt, pos = store.read_linkage(f, linkage)
            _p2, _n2, pos2 = store.read_linkage(f + 1, linkage)
        except Exception:
            continue
        nxt = np.asarray(nxt)
        ok = (nxt >= 0) & (nxt < len(pos2))
        if ok.sum() < 20:
            continue
        a = np.asarray(pos)[ok]
        d = np.asarray(pos2)[nxt[ok]] - a
        neighbours = cKDTree(a).query_ball_point(a, radius)
        for i, idx in enumerate(neighbours):
            idx = [j for j in idx if j != i]
            if len(idx) >= min_neighbours:
                devs.append(float(np.linalg.norm(d[i] - np.median(d[idx], axis=0))))
        steps.extend(np.linalg.norm(d, axis=1).tolist())
    return np.array(steps), np.array(devs)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=100)
    ap.add_argument("--radius", type=float, default=10.0, help="neighbourhood radius in mm (vfc_radius)")
    ap.add_argument("--linkage", default="ptv_is")
    a = ap.parse_args(argv)
    path = find_existing_store(Path(a.run_dir)) or Path(a.run_dir)
    store = RunStore(path, mode="r")
    stored = set(store.frames())
    frames = [f for f in range(a.first, a.last) if f in stored]
    steps, devs = deviations(store, frames, a.linkage, a.radius)
    if len(devs) < 100:
        raise SystemExit("too few links with enough neighbours: check the frame range and --radius")
    pct = [50, 90, 95, 98, 99]
    print(f"{len(devs)} links; median step {np.median(steps):.3f} mm/frame")
    print("deviation from the neighbours (mm/frame): " + ", ".join(f"{p}%: {np.percentile(devs, p):.3f}" for p in pct))
    print(
        f"suggested start: vfc_gate = {np.percentile(devs, 98):.2f} (the 98th percentile: about 2 % of the links "
        f"are stopped before the assignment); the 95th percentile, {np.percentile(devs, 95):.2f}, is stronger. "
        "Check the number of tracks (docs/recipes/accuracy-spatial-consensus.md)."
    )


if __name__ == "__main__":
    main()
