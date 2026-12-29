"""Audit replacement of existing pair matches by triples on the jet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .motion_recovery import batch
from .reassign import choose, owner


def run(root):
    rows = []
    for seq, folder in [(6, "conventional"), (7, "sequence7")]:
        src = root.parent.parent / "jet_cal" / folder
        cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
        store = RunStore(src / "res/run.zarr", mode="r")
        for t in range(3, 99):
            x, ids = store.read_correspondences(t)
            d = batch(t, store, cs, cp, False, release_pairs=True)
            if d is None:
                continue
            cand = d["ids"]
            own = owner(ids, cand)
            held = np.argmin(cand, axis=1)
            # Omitted view must be absent from the original pair as well.
            eligible = (own >= 0) & (ids[own, held] < 0) & ((ids[own] >= 0).sum(1) == 2)
            shared = ((cand == ids[own]) & (cand >= 0)).sum(1)
            shift = np.linalg.norm(d["x"] - x[own], axis=1)
            # Independent decisions for each withheld camera.
            for c in range(4):
                valid = eligible & (held == c)
                if not valid.any():
                    continue
                tree = cKDTree([(z.x, z.y) for z in store.read_targets(c, t)])
                uv = project_pixels(x[own], cs[c], cp)
                before = tree.query(uv)[0]
                ctrl = tree.query(uv + [8, 0])[0]
                # Time-shift control uses the same pixel and calibration.
                later = cKDTree(
                    [
                        (z.x, z.y)
                        for z in store.read_targets(c, t + 10 if t <= 88 else t - 10)
                    ]
                )
                test_uv = project_pixels(d["x"], cs[c], cp)
                shifted = later.query(test_uv)[0]
                angles = np.arange(16) * np.pi / 8
                offsets = 8 * np.c_[np.cos(angles), np.sin(angles)]
                ring = tree.query(test_uv[:, None] + offsets)[0]
                old_ring = tree.query(uv[:, None] + offsets)[0]
                nearby = np.stack(
                    [
                        cKDTree([(z.x, z.y) for z in store.read_targets(c, f)]).query(
                            test_uv
                        )[0]
                        for f in [t - 2, t - 1, t + 1, t + 2]
                    ]
                )
                for name, cost in [
                    ("geometry", d["rms"] ** 2),
                    ("motion", d["rms"] ** 2 + (d["fit"] + 0.25 * d["penalty"]).min(1)),
                ]:
                    ix = choose(
                        cand,
                        own,
                        np.column_stack([own, own]),
                        np.where(valid, cost, np.inf),
                    )
                    for h in ix:
                        rows.append(
                            dict(
                                seq=seq,
                                t=t,
                                held=c,
                                method=name,
                                original=own[h],
                                shared=shared[h],
                                shift=shift[h],
                                score=cost[h],
                                u=test_uv[h, 0],
                                v=test_uv[h, 1],
                                old_u=uv[h, 0],
                                old_v=uv[h, 1],
                                shifted=shifted[h],
                                **{f"ring{i}": v for i, v in enumerate(ring[h])},
                                **{
                                    f"old_ring{i}": v for i, v in enumerate(old_ring[h])
                                },
                                persistent=(nearby[:, h] <= 1).sum(),
                                before=before[h],
                                after=d["hit"][h],
                                ctrl_old=ctrl[h],
                                ctrl_new=d["ctrl"][h],
                            )
                        )
            if t % 10 == 0:
                print(seq, t, len(rows), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(root / "jet_swaps.csv", index=False)
    out["old"] = out.before <= 1
    out["new"] = out.after <= 1
    out["wins"] = out.new & ~out.old
    out["losses"] = out.old & ~out.new
    out["control"] = out.ctrl_new <= 1
    print(
        out.groupby(["seq", "method", "shared"])[
            ["old", "new", "wins", "losses", "control"]
        ]
        .agg(["size", "sum"])
        .to_string()
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
