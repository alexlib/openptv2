"""Count each additional all-peak link once across camera exclusions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters

from .metrics import _match
from .stream_overlap import frames, groups
from .stream_peaks import points
from .stream_replay import capture
from .stream_stereo import exclusive


def links(a, b):
    prior = {}
    for t, (u, v) in enumerate(zip(a, b)):
        idx = _match(u[:, 2:], v[:, 2:], 0.1)
        now = {int(i): int(j) for i, j in zip(u[idx >= 0, 0], v[idx[idx >= 0], 0])}
        for i, j in now.items():
            if prior.get(i) == j:
                yield (t, i), j
        prior = now


def run(root, seq):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    old = root.parent / "stereo46"
    base = frames(groups(old / f"{seq}_all.zarr"))
    total = {
        (t, i)
        for t in range(1, len(base))
        for i in set(base[t][:, 0].astype(int)) & set(base[t - 1][:, 0].astype(int))
    }
    extra = total - set(dict(links(base, frames(groups(old / f"{seq}_confirm.zarr")))))
    masks = {
        m: set(dict(links(base, frames(groups(root / f"{seq}_{m}.zarr")))))
        for m in ["motion", "bright", "stable", "top"]
    }
    flags = {k: np.zeros(5, int) for k in extra}
    held = [frames(groups(root / f"blind{seq}_{cam}.zarr")) for cam in range(4)]
    maps = [dict(links(base, h)) for h in held]
    prev = [{} for _ in range(4)]
    for t, batch in enumerate(capture(src, range(53, 99))):
        for c, data in enumerate(batch):
            a = held[c][t]
            pred = project_pixels(a[:, 2:], cs[c], cp)
            evidence = np.zeros((len(a), 5), int)
            evidence[:, 0] = 1
            for k, shift in enumerate([[0, 0], [8, 0], [0, 8]], 1):
                j, h = exclusive(pred + shift, points(data, True), 1.5).T
                evidence[j, k] = 1
                if k == 1:
                    evidence[j, 4] = (data["flags"][h] & 4) == 0
            now = dict(zip(a[:, 0], evidence))
            for i in base[t][:, 0].astype(int):
                key = (t, i)
                if key in extra and key in maps[c]:
                    tid = maps[c][key]
                    flags[key] += prev[c][tid] & now[tid]
            prev[c] = now
    rows = []
    for method, selected in [
        ("extra", extra),
        ("stable", extra & masks["stable"]),
        ("top", extra & masks["top"]),
        ("motion", extra & masks["motion"]),
        ("bright", extra & masks["bright"]),
    ]:
        n, s, x, y, w = np.stack([flags[k] for k in selected]).T
        rows.append(
            dict(
                seq=seq,
                selection=method,
                links=len(n),
                rebuilt=sum(n > 0),
                supported=sum(s > 0),
                twice=sum(s >= 2),
                dx=sum(x > 0),
                dy=sum(y > 0),
                weak_both=sum(w > 0),
            )
        )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    df = pd.DataFrame(run(root, 6) + run(root, 7))
    print(df.to_string(index=False))
    df.to_csv(root / "unique.csv", index=False)
