"""Validate added three-camera bridges with unused fourth-camera detections."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .ghost_compete import allocate
from .ghost_trial import targets
from .skip_track import track
from .stream_stereo import exclusive
from .symmetric_trial import catalogue


def run(root):
    out = []
    for seq in (6, 7):
        cfg = (
            root.parent
            / "jet_cal"
            / ("conventional" if seq == 6 else "sequence7")
            / "parameters_Run1.yaml"
        )
        cp, _, cs, _ = load_parameters(cfg)
        folder = root.parent / "band46"
        full = RunStore(folder / f"{seq}_all.zarr", mode="r")
        uv = [targets(full, t) for t in range(1, 46)]
        for omit in range(4):
            s = RunStore(folder / f"blind{seq}_{omit}.zarr", mode="r")
            cams = [c for c in range(4) if c != omit]
            data = [[u[c] for c in cams] for u in uv]
            pos = [
                s.read_correspondences(t)[0] if t % 2 else None for t in range(1, 46)
            ]
            for symmetric in (False, True):
                x = pos.copy()
                links, seen = track(
                    x,
                    data,
                    [cs[c] for c in cams],
                    cp,
                    1.3,
                    allocate,
                    0.5,
                    True,
                    symmetric=symmetric,
                )
                raw, keep, _ = catalogue(x, links, seen, 1)
                hits = set()
                control = set()
                for t in range(0, 44, 2):
                    keys = sorted(k for k in keep if k[0] == t)
                    if not keys:
                        continue
                    pts = np.array([raw[k[:3]][1] for k in keys])
                    px = project_pixels(pts, cs[omit], cp)
                    for shift, found in [(0, hits), (8, control)]:
                        found.update(
                            keys[i]
                            for i in exclusive(px + [shift, 0], uv[t + 1][omit], 1.5)[
                                :, 0
                            ]
                        )
                if not symmetric:
                    base, initial = keep, hits
                else:
                    added = keep - base
                    out.append(
                        dict(
                            seq=seq,
                            omit=omit,
                            base=len(base),
                            before=len(initial),
                            after=len(hits),
                            added=len(added),
                            confirmed=len(added & hits),
                            shifted=len(added & control),
                            lost=len(base - keep),
                            lost_confirmed=len((base - keep) & initial),
                        )
                    )
                    print(out[-1], flush=True)
    df = pd.DataFrame(out)
    print(df.sum())
    df.to_csv(root / "blind.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
