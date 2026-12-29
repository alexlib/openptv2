"""Refracted ray consistency against existing jet correspondences, a proxy only."""

import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from openptv2.loco import observation_rays
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .motion_stereo import motion


def signed(a, b):
    x, v = a
    y, w = b
    n = np.cross(v, w)
    return ((x - y) * n).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-12)


def main(root):
    for seq, name in [(6, "conventional"), (7, "sequence7")]:
        path = root.parent / "jet_cal" / name
        cp, _, cs, _ = load_parameters(path / "parameters_Run1.yaml")
        store = RunStore(path / "res/run.zarr", mode="r")

        @lru_cache(maxsize=24)
        def pts(t, c):
            return np.array([(z.x, z.y) for z in store.read_targets(c, t)])

        total = []
        for t in range(53, 99, 5):
            _, ids = store.read_correspondences(t)
            rows = []
            for c in range(4):
                u = pts(t, c)
                vel, q = motion([pts(f, c) for f in range(t - 2, t + 3)], 25)
                rows.append((u, vel, q, observation_rays(u, cs[c], cp)))
            for a, b in combinations(range(4), 2):
                m = (ids >= 0).all(1)
                ia = ids[m, a]
                ib = ids[m, b]
                u, v, q, ra = rows[a]
                y, w, p, rb = rows[b]
                # Vectorized coplanarity in the measurement medium.
                x, d = ra
                h, g = rb
                normal = np.cross(d[ia, None, :], g[None, :, :])
                miss = np.abs(
                    ((x[ia, None, :] - h[None, :, :]) * normal).sum(2)
                ) / np.maximum(np.linalg.norm(normal, axis=2), 1e-12)
                i, j = np.where(miss <= 0.12)

                def err(z):
                    return signed(
                        observation_rays((u + z * v)[ia[i]], cs[a], cp),
                        observation_rays((y + z * w)[j], cs[b], cp),
                    )

                speed = (err(0.01) - err(-0.01)) / 0.02
                ok = (q[ia[i]] <= 1.25) & (p[j] <= 1.25)
                pos = miss[i, j] ** 2
                comb = pos + 0.25 * np.where(ok, np.minimum(abs(speed), 0.05) ** 2, 0)
                match = ib[i] == j
                keep = i[match]
                ranks = []
                for z in [pos, comb]:
                    ref = np.full(len(ia), np.nan)
                    ref[keep] = z[match]
                    ranks.append(
                        np.bincount(i, weights=(z <= ref[i]), minlength=len(ia))[keep]
                    )
                total.append(
                    [t, a, b, len(ia), len(keep), *(int((r == 1).sum()) for r in ranks)]
                )
        a = np.array(total)
        print(name, a[:, 3:].sum(0))
        np.savetxt(
            root / f"jet{seq}_pair_agreement.csv",
            a,
            fmt="%d",
            delimiter=",",
            header="frame,a,b,reference,in_gate,geometry_top,motion_top",
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
