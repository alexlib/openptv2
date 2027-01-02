"""Serial wall timing from parameter loading through saved links."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from openptv2.config.parameter_manager import ParameterManager
from openptv2.correspondences import match_frame_correspondences
from openptv2.pipeline.ptv import (
    DEFAULT_HIGHPASS_FILTER_SIZE,
    detection_image,
    py_start_proc_c,
)
from openptv2.plugins.two_phase_tracking import track_store
from openptv2.segmentation import target_recognition
from openptv2.storage import RunStore

from .stream_replay import capture, segments
from .stream_stereo import confirm, stereo, targets


def run(root, seq, mode, *, first=53, stop=99):
    src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
    frames = list(range(first, stop))
    dest = root / f"wall{seq}_{mode}.zarr"
    if dest.exists():
        raise FileExistsError(dest)
    start = perf_counter()
    pm = ParameterManager()
    pm.from_yaml(src / "parameters_Run1.yaml")
    cp, _, vp, _, tp, cs, _ = py_start_proc_c(pm)
    size = pm.get_parameter("ptv").get("highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE)
    mask = pm.get_parameter("masking")
    s = RunStore(dest, mode="w")
    stream = capture(src, frames)
    for t in frames:
        if mode == "baseline":
            arr = []
            for c in range(4):
                with Image.open(src / f"img/cam{c}/{t:08d}.tif") as im:
                    arr.append(
                        target_recognition(
                            detection_image(np.asarray(im), cp, size, mask), tp, c, cp
                        )
                    )
            x, ids = match_frame_correspondences(arr, cp, cs, vp)
        else:
            rec = next(stream)
            x, ids = stereo(rec, cs, cp, vp, mode == "all")
            if mode == "confirm":
                ids = confirm(x, ids, rec, cs, cp)
            arr = [targets(a) for a in rec]
        for c, a in enumerate(arr):
            s.write_targets(c, t, a)
        s.write_correspondences(t, x, ids)
    links = track_store(
        s, frames, dict(pm.parameters["track"], bidirectional=True), list(cs), cp
    )
    wall = perf_counter() - start
    return dict(
        seq=seq, mode=mode, seconds=wall, links=sum(len(g) - 1 for g in segments(links))
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    rows = []
    for seq in (6, 7):
        modes = ["baseline", "confirm", "all"]
        for name in modes if seq == 6 else modes[::-1]:
            row = run(root, seq, name)
            print(row, flush=True)
            rows.append(row)
        rows.append(
            dict(
                seq=seq,
                mode="lpt",
                seconds=json.loads((root / f"lpt{seq}/time.json").read_text())["wall"],
                links=np.nan,
            )
        )
        pd.DataFrame(rows).to_csv(root / "wall.csv", index=False)
