"""Observe shared versus separated detections on the same blind jet tracks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels

from .appearance_trial import agreement
from .link_ledger import stage10
from .shared_peak import supports
from .stream_replay import segments


def run(root, seq, first, folder, omit):
    x, g, uv, own, cs, cp, r, allcs, data = stage10(root, seq, first, folder, omit)
    chains = segments(g)
    key = {p: k for k, chain in enumerate(chains) for p in chain}
    singles = [{} for _ in chains]
    pairs = []
    for t, v in enumerate(x):
        flux = np.load(root / f"{seq}_{first + t}_{omit}.npy")
        xy = project_pixels(v, allcs[omit], cp)
        obs = data[t][omit]
        d, j = cKDTree(obs).query(xy, k=2)
        good = (d[:, 0] < 1.5) & (d[:, 1] > 2.5)
        sep = cKDTree(xy).query(xy, k=2)[0][:, 1]
        for i in np.flatnonzero(good & (sep > 4)):
            if (t, i) in key:
                singles[key[t, i]][t] = (flux[j[i, 0]], xy[i], obs[j[i, 0]])
        a, b = cKDTree(xy).query_pairs(1.5, output_type="ndarray").T
        use = good[a] & good[b] & (j[a, 0] == j[b, 0]) & (sep[a] > 0.2) & (sep[b] > 0.2)
        for i, k in zip(a[use], b[use], strict=True):
            if (t, i) not in key or (t, k) not in key:
                continue
            pairs.append(
                (t, key[t, i], key[t, k], flux[j[i, 0]], xy[i], xy[k], obs[j[i, 0]])
            )
    for t, i, k, total, p, q, peak in pairs:
        # Choose nearest isolated times, hold one out per particle as a matched control.
        records = []
        for idx in (i, k):
            times = sorted(
                (u for u in singles[idx] if abs(u - t) <= 12),
                key=lambda u: (abs(u - t), u),
            )
            if len(times) < 3:
                break
            ref = np.median([singles[idx][u][0] for u in times[1:7]])
            records.append((ref, *singles[idx][times[0]]))
        if len(records) != 2:
            continue
        a, b = records
        mid = (p + q) / 2
        weighted = (p * a[0] + q * b[0]) / (a[0] + b[0])
        swapped = p + q - weighted
        yield dict(
            midpoint=np.linalg.norm(peak - mid),
            weighted=np.linalg.norm(peak - weighted),
            swapped=np.linalg.norm(peak - swapped),
            seq=seq,
            first=first,
            omit=omit,
            frame=t,
            pair=f"{min(i, k)}-{max(i, k)}",
            separation=np.linalg.norm(p - q),
            total=total,
            A=a[0],
            B=b[0],
            single_a=a[1],
            single_b=b[1],
            geometry=(int(supports(q, p, peak)) + int(supports(p, q, peak))) / 2,
            control=(
                int(supports(a[2] + q - p, a[2], a[3]))
                + int(supports(b[2] + p - q, b[2], b[3]))
            )
            / 2,
            positive=(
                int(agreement(total, a[0], b[0]) > 0)
                + int(agreement(total, b[0], a[0]) > 0)
            )
            / 2,
            negative=(
                int(agreement(a[1], a[0], b[0]) > 0)
                + int(agreement(b[1], b[0], a[0]) > 0)
            )
            / 2,
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for c in range(4):
        for t, f in [(1, "band46"), (53, "stereo46")]:
            for s in (6, 7):
                rows.extend(run(root, s, t, f, c))
                print(c, t, s, len(rows), flush=True)
                pd.DataFrame(rows).to_csv(root / "crossings.csv", index=False)
