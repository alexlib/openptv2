"""Compare the same detected three views with raw and corrected faint fourth views."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .jet_check import read
from .volume_field import UV, XYZ, D, polynomial, reconstruct


def run(root):
    keys = ["seq", "track", "t"]
    w = pd.read_csv(root / "windows.csv").query("cam==2")
    a = pd.read_csv(root / "faint.csv")[keys + D].merge(
        w, on=keys, validate="one_to_one"
    )
    scores = []
    for seq, src in [(6, "conventional"), (7, "sequence7")]:
        folder = root.parent / "jet_cal" / src
        cp, _, cs, _ = load_parameters(folder / "parameters_Run1.yaml")
        store = RunStore(folder / "res/run.zarr", mode="r")
        link = read(folder)
        train = a[a.seq != seq]
        test = a[a.seq == seq].sort_values(["track", "t"]).reset_index(drop=True)
        uv = np.empty((len(test), 4, 2))
        kept = [0, 1, 3]
        for t, g in test.groupby("t"):
            x, ids = store.read_correspondences(int(t))
            block = link[link[:, 1] == t]
            # Stored linkage rows are verified against the correspondence order.
            np.testing.assert_allclose(x, block[:, 2:], atol=1e-7)
            lookup = {k: i for i, k in enumerate(block[:, 0]) if k >= 0}
            ix = np.array([lookup[k] for k in g.track])
            assert (ids[ix, 2] < 0).all() and (ids[ix][:, kept] >= 0).all()
            for c in kept:
                pts = np.array([(z.x, z.y) for z in store.read_targets(c, int(t))])
                uv[g.index, c] = pts[ids[ix, c]]
        seed = reconstruct(uv[:, kept], [cs[i] for i in kept], cp)
        np.testing.assert_allclose(seed, test[XYZ].values, atol=1e-7)
        spot = test[UV].values + test[D].values
        xsets = dict(seed=seed)
        for name, bias in [
            ("uncorrected", 0),
            ("constant", train[D].median().values),
            ("volume", polynomial(train[XYZ].values, train[D].values, seed)),
        ]:
            uv[:, 2] = spot - bias
            xsets[name] = reconstruct(uv, cs, cp)
        t = test.t.values
        ids = test.track.values
        ix = (ids[2:] == ids[:-2]) & (t[2:] - t[:-2] == 2)
        for name, x in xsets.items():
            second = np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=1)[ix] * 1000
            scores.append(
                dict(
                    seq=seq,
                    method=name,
                    centers=len(x),
                    triples=len(second),
                    shift=np.median(np.linalg.norm(x - seed, axis=1)) * 1000,
                    median=np.median(second),
                    p90=np.percentile(second, 90),
                )
            )
    d = pd.DataFrame(scores)
    print(d.to_string(index=False))
    d.to_csv(root / "refit.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
