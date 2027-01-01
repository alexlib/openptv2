"""Deduplicated rotated-view audit and a second, more sensitive verification pass."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters

from .promotion_blind import rebuild
from .promotion_unique import links
from .stream_overlap import frames, groups
from .stream_peaks import points
from .stream_stereo import exclusive


def audit(root, seq, old, return_evidence=False):
    first = 53 if old else 1
    folder = root.parent / "stereo46" if old else root
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")

    def read(path):
        return frames(groups(path, first), first)

    base = read(folder / f"{seq}_all.zarr")
    keys = {
        (t, int(i))
        for t in range(1, len(base))
        for i in set(base[t][:, 0]) & set(base[t - 1][:, 0])
    }
    prevmode = "confirm" if old else "strong"
    common = set(dict(links(base, read(folder / f"{seq}_{prevmode}.zarr"))))
    masks = {"all": keys, prevmode: common}
    if not old:
        for mode in ["band", "top", "stable"]:
            masks[mode] = set(dict(links(base, read(root / f"{seq}_{mode}.zarr"))))
    flags = {k: np.zeros(7, int) for k in keys}
    for c in range(4):
        path = root / f"blind{seq}_{c}.zarr"
        if not old and not path.exists():
            rebuild(root, seq, c, first)
        blind = read(path)
        lookup = dict(links(base, blind))
        prior = {}
        from PIL import Image

        from .stream_peaks import Raster

        det = Raster(root.parent / "loc_all/peaks.so", 2304, 1720, 49, 10, wide=True)
        for t, a in enumerate(blind):
            with Image.open(src / f"img/cam{c}/{first + t:08d}.tif") as im:
                det.push(np.asarray(im))
            data, dropped = det.finish()
            assert not dropped
            full = points(data, True)
            standard = full[
                (data["peak"] >= 55) & (data["peak"].astype(int) - data["bg"] >= 15)
            ]
            pred = project_pixels(a[:, 2:], cs[c], cp)
            check = np.zeros((len(a), 7), int)
            check[:, 0] = 1
            for k, xy in enumerate([standard, full]):
                for j, shift in enumerate([[0, 0], [8, 0], [0, 8]]):
                    take, _ = exclusive(pred + shift, xy, 1.5).T
                    check[take, 1 + 3 * k + j] = 1
            now = dict(zip(a[:, 0], check))
            for i in base[t][:, 0].astype(int):
                key = (t, i)
                if key in lookup:
                    tid = lookup[key]
                    flags[key] += prior[tid] & now[tid]
            prior = now
    if return_evidence:
        return flags
    rows = []
    for name, mask in masks.items():
        for pool, sel in [("total", mask), ("extra", mask - common)]:
            if not sel:
                continue
            df = pd.DataFrame(
                [(*k, *flags[k]) for k in sel],
                columns=["t", "id", "rebuilt", "hit", "dx", "dy", "low", "lx", "ly"],
            )
            miss = df[df.hit == 0]
            recover = miss[miss.low > 0]
            rows.append(
                dict(
                    seq=seq,
                    mode=name,
                    pool=pool,
                    links=len(sel),
                    supported=sum(df.hit > 0),
                    tracks=df.id.nunique(),
                    unresolved=len(miss),
                    affected=miss.id.nunique(),
                    other_supported=len(
                        set(miss.id) & {i for (t, i), v in flags.items() if v[1] > 0}
                    ),
                    rebuilt=sum(miss.rebuilt > 0),
                    new=len(recover),
                    new_tracks=recover.id.nunique(),
                    control_x=sum(miss.lx > 0),
                    control_y=sum(miss.ly > 0),
                    twice=sum(recover.low >= 2),
                )
            )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    old = sys.argv[2] == "old"
    rows = []
    for seq in [6, 7]:
        rows.extend(audit(root, seq, old))
        pd.DataFrame(rows).to_csv(root / "band_audit.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
