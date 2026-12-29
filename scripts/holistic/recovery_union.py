"""Bridge first, then attempt additional recoveries with image motion."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.storage import RunStore

from .comparison import CASE, truth
from .metrics import _match


def run(root):
    gt = truth()
    s = RunStore(CASE / "res/run_band.zarr", mode="r")
    cuts = pd.read_csv(root / "recovery_summary.csv")
    cuts = cuts[cuts.target == 0.99].set_index("method").cut
    output = []
    (root / "points").mkdir(exist_ok=True)
    for source, folder in [("records", "stb"), ("extra", "extra")]:
        rows = pd.read_csv(root / f"{source}.csv")
        for t, g in rows.groupby("frame"):
            d = dict(np.load(root / folder / f"{t:02}.npz"))
            base, ids = s.read_correspondences(t)
            y = gt["pos_mm"][gt["frame"] == t + 1]
            k = _match(base, y, 0.03)
            y = np.delete(y, k[k >= 0], axis=0)
            actual = cKDTree(y)
            left, _ = s.read_correspondences(t - 1)
            right, _ = s.read_correspondences(t + 1)
            main = g[(g.method == "midpoint") & (g.score <= cuts.midpoint)]
            u = d["ids"][main.candidate]
            for c in range(4):
                claimed = u[:, c][u[:, c] >= 0]
                assert len(np.unique(claimed)) == len(claimed)
                assert not np.isin(claimed, ids[:, c]).any()
            x = d["x"][main.candidate]
            mid = (left[main.end0] + right[main.end1]) / 2
            used = _match(x, y, 0.03)
            rest = np.delete(y, used[used >= 0], axis=0)
            for method in ["single", "multi", "multi_time"]:
                q = g[(g.method == method) & (g.score <= cuts[method])]
                v = d["ids"][q.candidate]
                available = np.ones(len(q), bool)
                for c in range(4):
                    available &= ~np.isin(v[:, c], u[u[:, c] >= 0, c])
                z = d["x"][q.candidate[available]]
                sep = cKDTree(x).query(z)[0] > 0.03
                z = z[sep]
                full = np.vstack([x, z])
                combined = np.vstack([(mid + x) / 2, z])
                if method == "multi" and t >= 50:
                    obs = np.vstack([u, v[available][sep]])
                    for c in range(4):
                        used_ids = obs[obs[:, c] >= 0, c]
                        assert len(used_ids) == len(np.unique(used_ids))
                        assert not np.isin(used_ids, ids[:, c]).any()
                    np.savez(
                        root / "points" / f"{t:02}.npz",
                        raw=full,
                        blended=combined,
                        ids=obs,
                        bridge_count=len(x),
                        endpoints=main[["end0", "end1"]].values,
                    )

                good = (_match(z, rest, 0.03) >= 0).sum()
                output.append(
                    dict(
                        frame=t,
                        source=source,
                        method=method,
                        main=len(x),
                        true=(used >= 0).sum(),
                        both=main.both.sum(),
                        mid_only=(_match(mid, y, 0.03) >= 0).sum(),
                        half=(_match((mid + x) / 2, y, 0.03) >= 0).sum(),
                        extra=len(z),
                        correct=good,
                        full=(_match(full, y, 0.03) >= 0).sum(),
                        blended=(_match(combined, y, 0.03) >= 0).sum(),
                    )
                )
    r = pd.DataFrame(output)
    r.to_csv(root / "union.csv", index=False)
    print(
        r.assign(part=np.where(r.frame < 50, "dev", r.source))
        .groupby(["part", "method"])
        .sum(numeric_only=True)
        .to_string()
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
