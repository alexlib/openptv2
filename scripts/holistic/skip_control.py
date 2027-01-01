"""Matched tracker, timed stereo and linking on 13 real TIFF sets from test_STB."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.plugins.two_phase_tracking import TwoPhaseTracker, TwoPhaseTrackerConfig
from openptv2.recorrespond import load_parameters

from .comparison import CASE, truth
from .skip_track import track
from .skip_truth import score
from .stream_peaks import Raster, points
from .stream_stereo import stereo


def run(root):
    cp, vp, cs, _ = load_parameters(CASE / "parameters_band.yaml")
    gt = truth()
    det = Raster(root.parent / "loc_all/peaks.so", 1024, 1024, 50, 20)
    rows = []
    for first in [52, 78]:
        for skip in [True, False] if first == 52 else [False, True]:
            start = perf_counter()
            x = []
            uv = []
            for i in range(13):
                rec = []
                for c in range(4):
                    with Image.open(
                        CASE / f"img/cam{c + 1}/img{first + i:05d}.tif"
                    ) as im:
                        det.push(np.asarray(im))
                    data, lost = det.finish()
                    assert lost == 0
                    rec.append(data)
                if skip and i % 2:
                    x.append(None)
                    uv.append([points(a) for a in rec])
                else:
                    x.append(stereo(rec, cs, cp, vp, True, False)[0])
                    uv.append(None)
            if skip:
                links, _ = track(x, uv, cs, cp, 0.4)
            else:
                links = TwoPhaseTracker(
                    TwoPhaseTrackerConfig(v_max=0.2, max_gap=1, bidirectional=True)
                ).track_frames(x)
            wall = perf_counter() - start
            assert (
                len({(t, i) for t, i, u, j in links})
                == len(links)
                == len({(u, j) for t, i, u, j in links})
            )
            rows.append(
                dict(first=first, skip=skip, wall=wall, **score(gt, x, links, first))
            )
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(root / "control.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
