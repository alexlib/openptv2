"""Check actual reattachment vs dropout, using exactly the original detection IDs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet


def main(root):
    base = root.parent / "jet_audit"
    for seq, path in [(6, base), (7, root / "base7")]:
        old = RunStore(path / "False/res/run.zarr", mode="r")
        new = RunStore(root / f"rev{seq}/False/res/run.zarr", mode="r")
        data = pd.read_csv(path / "pairs.csv").dropna()
        results = []
        for row in data.itertuples():
            f = row.frame
            ids = old.read_correspondences(f)[1][[row.i, row.j]].max(0)
            q = new.read_correspondences(f)[1]
            for c, i in enumerate(ids):
                u = old.read_targets(c, f)[i]
                v = new.read_targets(c, f)[i]
                assert (u.x, u.y) == (v.x, v.y)
            common = (q == ids).sum(1)
            count = int(common.max())
            linked = []
            for store in [old, new]:
                b = BlockSet(store.root["linkage/ptv_is"]).read(f)
                mask = (store.read_correspondences(f)[1] == ids).sum(1) >= 2
                linked.append(int(np.sum(mask & ((b["prev"] >= 0) | (b["next"] >= 0)))))
            results.append(
                [
                    f,
                    row.i,
                    row.j,
                    count,
                    (common == 2).sum(),
                    (common > 0).sum(),
                    *linked,
                ]
            )
        d = pd.DataFrame(
            results,
            columns="frame i j largest same_pair_parts fragments old_linked new_linked".split(),
        )
        print(seq, d.to_string(index=False))
        d.to_csv(root / f"retention{seq}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
