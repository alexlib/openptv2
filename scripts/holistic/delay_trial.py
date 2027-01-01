"""Evaluate gap recovery on fixed synthetic and jet windows."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore

from .comparison import CASE, truth
from .delay_bridge import append_gaps, recover
from .delay_data import WINDOWS
from .ghost_compete import allocate
from .ghost_trial import targets
from .skip_track import track
from .skip_truth import score
from .stream_replay import segments
from .stream_stereo import exclusive


def prepare(root, seq, first, folder, omit, length=None):
    cfg = (
        CASE / "parameters_band.yaml"
        if not seq
        else root.parent
        / "jet_cal"
        / ("conventional" if seq == 6 else "sequence7")
        / "parameters_Run1.yaml"
    )
    cp, _, cs, _ = load_parameters(cfg)
    src = root.parent / folder
    full = RunStore(src / (f"{seq}_all.zarr" if seq else "stream.zarr"), mode="r")
    s = (
        full
        if omit < 0
        else RunStore(
            (root.parent / "promotion46" if first == 53 else src)
            / f"blind{seq}_{omit}.zarr",
            mode="r",
        )
    )
    frames = range(first, first + (length or (45 if seq else 13)))
    cameras = [c for c in range(4) if c != omit]
    cal = [cs[c] for c in cameras]
    data = [targets(full, t) for t in frames]
    uv = [[u[c] for c in cameras] for u in data]
    x = [None] * len(frames)
    used = [None] * len(frames)
    for k in range(0, len(x), 2):
        x[k], ids = s.read_correspondences(frames[k])
        used[k] = ids[:, cameras]
    r = 1.3 if seq else 0.4
    links, seen = track(x, uv, cal, cp, r, allocate, 0.5, True, symmetric=True)
    for t, ids in seen.items():
        used[t] = ids
    return x, links, uv, used, cal, cp, r, cs, data


def case(root, seq, first, folder, gt, omit=-1, span=4):
    x, links, uv, used, cal, cp, r, cs, data = prepare(root, seq, first, folder, omit)
    start = perf_counter()
    accepted, n = recover(x, links, uv, used, cal, cp, r, span=span)
    elapsed = perf_counter() - start
    rev = [(len(x) - 1 - u, j, len(x) - 1 - t, i) for t, i, u, j in links]
    back, _ = recover(x[::-1], rev, uv[::-1], used[::-1], cal, cp, r, span=span)
    assert {(t, i, j, tuple(ids.flatten())) for (t, i, j), _, ids in accepted} == {
        (len(x) - 1 - span - t, j, i, tuple(ids[::-1].flatten()))
        for (t, i, j), _, ids in back
    }
    for minimum in (0, 3, 2):
        selected = [
            g for g in accepted if minimum and ((g[2] >= 0).sum(1) >= minimum).all()
        ]
        pos, out = append_gaps(x, links, selected)
        gs = segments(out)
        row = dict(
            span=span,
            seq=seq,
            first=first,
            omit=omit,
            views=minimum,
            proposed=n,
            selected=len(selected),
            seconds=elapsed,
            chains=len(gs),
            links=sum(len(g) - 1 for g in gs),
        )
        if not seq:
            row.update(score(gt, pos, out, first))
        if omit >= 0 and minimum and span == 4:
            row.update(heldout(selected, x, cs, cp, omit, data))
        print(row, flush=True)
        yield row


def heldout(selected, x, cs, cp, omit, data):
    support = np.zeros((len(selected), 3), int)
    control = support.copy()
    reserved = support.copy()
    shifted = support.copy()
    for t in range(1, len(x) - 1):
        ix = [
            (k, t - a - 1)
            for k, ((a, _, _), _, _) in enumerate(selected)
            if a < t < a + 4
        ]
        if not ix:
            continue
        px = project_pixels(np.array([selected[k][1][j] for k, j in ix]), cs[omit], cp)
        for shift, arr in [(0, support), (8, control)]:
            for i in exclusive(px + [shift, 0], data[t][omit], 1.5)[:, 0]:
                arr[ix[i]] = 1
        free = np.ones(len(data[t][omit]), bool)
        taken = exclusive(project_pixels(x[t], cs[omit], cp), data[t][omit], 1.5)
        free[taken[:, 1]] = False
        for shift, arr in [(0, reserved), (8, shifted)]:
            for i in exclusive(px + [shift, 0], data[t][omit][free], 1.5)[:, 0]:
                arr[ix[i]] = 1
    return dict(
        reserved=sum(reserved.sum(1) >= 2),
        reserved_control=sum(shifted.sum(1) >= 2),
        two_hits=sum(support.sum(1) >= 2),
        control=sum(control.sum(1) >= 2),
        three_hits=sum(support.sum(1) == 3),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    gt = truth()
    rows = []
    for args in (
        [
            (0, k, v, gt, -1, span)
            for k, v in {59: "delay8_stb", **WINDOWS}.items()
            for span in (4, 2)
        ]
        + [(seq, 53, "stereo46", gt) for seq in [6, 7]]
        + [(seq, 1, "band46", gt, -1, 2) for seq in [6, 7]]
        + [(seq, 1, "band46", gt, c) for c in range(-1, 4) for seq in [6, 7]]
    ):
        rows.extend(case(root, *args))
        pd.DataFrame(rows).to_csv(root / "trial.csv", index=False)
