"""Measure real four-camera yield and sensitivity to reversing the same frames."""

import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .ghost_trial import methods, targets
from .skip_track import track
from .stream_replay import segments


def run(root):
    out = []
    for seq in (6, 7):
        src = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
        s = RunStore(root.parent / "band46" / f"{seq}_all.zarr", mode="r")
        frames = range(1, 46)
        uv = [targets(s, t) for t in frames]
        pos = [s.read_correspondences(t)[0] if t % 2 else None for t in frames]
        for name, fn in methods(cs, cp).items():
            sets = []
            for step in (1, -1):
                x = pos[::step]
                start = perf_counter()
                links, seen = track(x, uv[::step], cs, cp, 1.3, fn, 0.5, True)
                seconds = perf_counter() - start
                keys = set()
                for g in segments(links):
                    for (t, i), (_, k), (u, j) in zip(g[::2], g[1::2], g[2::2]):
                        a, b = (t, i), (u, j)
                        if step < 0:
                            a, b = (44 - u, j), (44 - t, i)
                        keys.add((a, b, tuple(seen[t + 1][k])))
                sets.append(keys)
                if step == 1:
                    elapsed = seconds
            f, r = sets
            if name == "greedy":
                base = f
            out.append(
                dict(
                    seq=seq,
                    method=name,
                    forward=len(f),
                    reverse=len(r),
                    diff=len(f ^ r),
                    new=len(f - base),
                    lost=len(base - f),
                    seconds=elapsed,
                )
            )
            print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(root / "four.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
