"""Change one tracker setting at a time using identical stored STB point clouds."""

import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

from openptv2.plugins.two_phase_tracking import track_store
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .skip_truth import score


def run(root):
    cp, _, cs, p = load_parameters(CASE / "parameters_band.yaml")
    gt = truth()
    frames = list(range(78, 91))
    rows = []
    q = dict(q_seed=None, q_young=0)
    variants = dict(
        default={},
        distance=dict(cost_mode="3d"),
        one_step=dict(max_gap=1),
        no_quality=q,
        no_confirm=dict(confirm_tol=None),
        combined=dict(cost_mode="3d", max_gap=1, confirm_tol=None, **q),
    )
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "copy.zarr"
        shutil.copytree(root.parent / "stereo_stb/stream.zarr", dest)
        s = RunStore(dest, mode="a")
        x = [s.read_correspondences(t)[0] for t in frames]
        for name, settings in variants.items():
            cfg = dict(p["track"], bidirectional=True)
            cfg.update(settings)
            links = track_store(s, frames, cfg, cs, cp)
            rows.append(dict(test=name, **score(gt, x, links)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(root / "ablation.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
