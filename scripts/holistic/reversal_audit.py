"""Compare forward, bidirectional and reverse-order tracking on fixed reconstructions."""

import sys
from pathlib import Path

import numpy as np

from openptv2.plugins.two_phase_tracking import track_store
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore
from scripts.holistic.comparison import CASE, truth
from scripts.holistic.metrics import _match


class ReadOnly(RunStore):
    def write_linkage_many(self, *args, **kwargs):
        pass

    def write_point_quality_many(self, *args, **kwargs):
        pass


def get_edges(source, cp, cs, cfg, frames, both):
    ls = track_store(source, frames, dict(cfg, bidirectional=both), cs, cp)
    return np.array(
        [
            (
                min(frames[a], frames[b]),
                i if frames[a] < frames[b] else j,
                j if frames[a] < frames[b] else i,
            )
            for a, i, b, j in ls
            if b == a + 1
        ],
        dtype=int,
    )


def run(folder, jet):
    src = folder / "False" if jet else CASE
    cp, vp, cs, cfg = load_parameters(
        src / ("parameters_Run1.yaml" if jet else "parameters_band.yaml")
    )
    source = ReadOnly(src / ("res/run.zarr" if jet else "res/run_band.zarr"), mode="r")
    frames = list(range(1, 101) if jet else range(50, 100))
    for name, both, rev in [
        ("both", True, False),
        ("reverse", True, True),
        ("forward", False, False),
        ("backward", False, True),
    ]:
        edges = get_edges(
            source, cp, cs, cfg["track"], frames[::-1] if rev else frames, both
        )
        np.save(folder / (("jet_" if jet else "stb_") + name + ".npy"), edges)
        print("Saved", name, edges.shape, flush=True)
    if not jet:
        t = truth()
        for dist in [0.03, 0.1]:
            mapping = {}
            for f in frames:
                xyz = source.read_correspondences(f)[0]
                mask = t["frame"] == f + 1
                ids = t["particle_id"][mask]
                k = _match(xyz, t["pos_mm"][mask], dist)
                mapping[str(f)] = np.where(k >= 0, ids[k], -1)
            np.savez(folder / f"truth{dist}.npz", **mapping)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2] == "jet")
