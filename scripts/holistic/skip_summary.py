"""Join exact keys to earlier audits. Keep isolated and overlapping evidence separate."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .jet_check import chains
from .promotion_unique import links
from .stream_overlap import frames, groups


def report(root):
    base = root.parent / "band46"
    d = pd.read_csv(base / "skip.csv")
    rows = []
    no = (d.camera == 0) & (d.faint == 0)
    for name, sel in [
        ("all", d.t > 0),
        ("shared_band", d.band),
        ("outside_band", ~d.band),
        ("unresolved", no),
        ("no_support", no & (d.exact == 0)),
    ]:
        g = d[sel]
        rows.append(
            dict(
                group=name,
                n=len(g),
                segments=g.groupby(["seq", "segment"]).ngroups,
                exact=sum(g.exact > 0),
                both=sum(g.exact == 2),
                two_possible=sum(g.possible == 2),
                shift=sum(g["shift"] > 0),
                abrupt=sum(g.kink > 0.12),
                large=sum(g.kink > 0.25),
                slow=sum(g.speed < 0.01),
            )
        )
    pd.DataFrame(rows).to_csv(root / "evidence.csv", index=False)
    results = []
    for seq in (6, 7):
        gs = groups(base / f"{seq}_all.zarr", 1)
        ref = frames(gs, 1)
        joint = []
        for first in (1, 2):
            sk = groups(root / f"skip{seq}_{first}.zarr", first, 45)
            keys = set(dict(links(ref, frames(sk, 1))))
            joint.append(keys)
            selected = d[(d.seq == seq) & (d.t >= first) & (d.t < first + 44)]
            m = selected.set_index(["t", "segment"]).index.isin(keys)
            results.append(
                dict(
                    seq=seq,
                    first=first,
                    skip=sum(len(g) - 1 for g in sk),
                    ref=len(selected),
                    common=sum(m),
                    camera=sum(selected.camera > 0),
                    retained=sum((selected.camera > 0) & m),
                )
            )
        print(seq, "both anchor choices", len(joint[0] & joint[1]))
    pd.DataFrame(results).to_csv(root / "agreement.csv", index=False)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
