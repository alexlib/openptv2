"""Audit frozen cutoffs and masked four-camera reference triples."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.storage import RunStore

from .recovery_score import select


def jet(root):
    results = []
    for name, folder in [("hide6", "conventional"), ("hide7", "sequence7")]:
        store = RunStore(
            root.parent.parent / "jet_cal" / folder / "res/run.zarr", mode="r"
        )
        for f in sorted((root / name).glob("*.npz")):
            t = int(f.stem)
            if t < 53:
                continue
            _, ids = store.read_correspondences(t)
            refs = ids[(ids >= 0).all(1)]
            d = dict(np.load(f))
            term = d["fit"] + 0.25 * d["penalty"]
            pos = d["rms"] ** 2
            for c in range(4):
                ix = np.where(d["ids"][:, c] < 0)[0]
                other = np.arange(4) != c
                known = set(map(tuple, refs[:, other]))
                correct = np.array(
                    [tuple(row) in known for row in d["ids"][ix][:, other]], bool
                )
                for method, z in [
                    ("geometry", pos),
                    ("single", pos + term[:, 0]),
                    ("multi", pos + term.min(1)),
                ]:
                    chosen = select(d["ids"][ix], z[ix])
                    for fraction in (0.5, 1.0):
                        selected = chosen[: int(len(refs) * fraction)]
                        results.append(
                            dict(
                                dataset=name,
                                t=t,
                                held=c,
                                method=method,
                                fraction=fraction,
                                reference=len(refs),
                                selected=len(selected),
                                exact=correct[selected].sum(),
                                hit=(d["hit"][ix[selected]] <= 1).sum(),
                                control=(d["ctrl"][ix[selected]] <= 1).sum(),
                            )
                        )
    out = pd.DataFrame(results)
    out.to_csv(root / "masked_jet.csv", index=False)
    print(
        out.groupby(["dataset", "fraction", "method"])[
            ["reference", "selected", "exact", "hit", "control"]
        ]
        .sum()
        .to_string()
    )


def synthetic(root):
    cuts = pd.read_csv(root / "recovery_summary.csv")
    cuts = cuts[cuts.target == 0.99].set_index("method").cut
    frames = []
    for part, file in [("initial", "records.csv"), ("extension", "extra.csv")]:
        df = pd.read_csv(root / file)
        df = df[(df.frame >= 50) & (df.score <= df.method.map(cuts))]
        for (t, name), g in df.groupby(["frame", "method"]):
            used = set()
            keep = []
            for ix, l, r in zip(g.index, g.end0, g.end1):
                if (0, l) in used or (1, r) in used:
                    continue
                used.update([(0, l), (1, r)])
                keep.append(ix)
            frames.append(
                dict(
                    part=part,
                    t=t,
                    method=name,
                    original=g.baseline.iloc[0],
                    matched=g.matched.iloc[0],
                    truth=g.total.iloc[0],
                    added=len(g),
                    correct=g["0.03"].sum(),
                    secondary=g["0.1"].sum(),
                    both=g.both.sum(),
                    unique=len(keep),
                    unique_both=g.loc[keep, "both"].sum(),
                )
            )
    out = pd.DataFrame(frames)
    out.to_csv(root / "recovery_frames.csv", index=False)
    print(out.groupby(["part", "method"]).sum(numeric_only=True).to_string())


if __name__ == "__main__":
    root = Path(sys.argv[1])
    jet(root)
    synthetic(root)
