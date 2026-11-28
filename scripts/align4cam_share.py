"""How many links of a finished run change their camera set?  (No truth needed.)

Reads res/run.zarr: for every link of the 'ptv_is' linkage it compares which cameras
saw the particle at both ends.  Only these links can carry a calibration jump, so this
share is the ceiling of what track.align_4cam can improve.  See docs/camera-subset-alignment.md.

    uv run python scripts/align4cam_share.py <run folder> [--linkage ptv_is]
"""

import argparse
from pathlib import Path

import numpy as np

from openptv2.storage import RunStore, find_existing_store


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--linkage", default="ptv_is")
    a = ap.parse_args()
    st = RunStore(find_existing_store(a.run), mode="r")
    frames = sorted(st.linkage_frames(a.linkage))
    cams, nxt = {}, {}
    for f in frames:
        _, c = st.read_correspondences(f, raw=True)
        cams[f] = c >= 0
        nxt[f] = np.asarray(st.read_linkage(f, a.linkage)[1])
    kinds = {"all cameras": 0, "same partial set": 0, "set changes": 0}
    for f in frames:
        if f + 1 not in cams:
            continue
        for r in np.flatnonzero((nxt[f] >= 0) & (nxt[f] < len(cams[f + 1]))):
            c0, c1 = cams[f][r], cams[f + 1][nxt[f][r]]
            if c0.all() and c1.all():
                kinds["all cameras"] += 1
            elif (c0 == c1).all():
                kinds["same partial set"] += 1
            else:
                kinds["set changes"] += 1
    tot = max(sum(kinds.values()), 1)
    for k, v in kinds.items():
        print(f"{k:18s} {v:8d}  {100 * v / tot:5.1f} %")
    share = 100 * kinds["set changes"] / tot
    print("-> a share below ~5 % leaves little for track.align_4cam to improve" if share < 5 else "-> a fair share of links can carry a jump")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
