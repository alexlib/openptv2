"""Rate identity errors against manifest labels on actual image-derived correspondences."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore
from openptv2.storage.linkage_blocks import BlockSet

from .comparison import CASE, truth
from .metrics import _match
from .skip_track import track
from .stream_replay import segments


def score(gt, x, links, first=78):
    labels = []
    for t, pos in enumerate(x):
        select = gt["frame"] == first + 1 + t
        k = _match(pos, gt["pos_mm"][select], 0.03)
        labels.append(np.where(k >= 0, gt["particle_id"][select][k], -1))
    good = bad = missing = 0
    for g in segments(links):
        ids = np.array([labels[t][i] for t, i in g])
        valid = (ids[:-1] >= 0) & (ids[1:] >= 0)
        equal = ids[:-1] == ids[1:]
        good += sum(valid & equal)
        bad += sum(valid & ~equal)
        missing += sum(~valid)
    return dict(
        correct=good,
        switches=bad,
        unmatched=missing,
        precision=good / (good + bad + missing),
        recall=good / 150000,
    )


def run(root):
    cp, _, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    gt = truth()
    rows = []
    for mode in ["baseline", "stream"]:
        s = RunStore(root.parent / "stereo_stb" / f"{mode}.zarr", mode="r")
        blocks = BlockSet(s.root["linkage/ptv_is"])
        links = []
        x = []
        uv = []
        for t in range(78, 91):
            b = blocks.read(t)
            x.append(b["pos"])
            uv.append(
                [
                    np.asarray(s.root[f"targets/cam_{c}/frame_{t:06d}"])[:, 1:3]
                    for c in range(4)
                ]
            )
            if t < 90:
                links.extend(
                    (t - 78, i, t - 77, j) for i, j in enumerate(b["next"]) if j >= 0
                )
        rows.append(dict(mode=mode, **score(gt, x, links)))
        if mode == "stream":
            x[1::2] = [None] * 6
            links, _ = track(x, uv, cs, cp, 0.4)
            rows.append(dict(mode="skip", **score(gt, x, links)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(root / "skip_truth.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
