"""Would ``track.align_4cam`` help on this run? A held-out leave-one-camera-out (LOCO) test.

Clean 4-camera points of a finished run (``res/run.zarr``, from the sequence step) are split into two halves by frame:
the alignment field is fitted on one half and tested on the other. For each camera in turn, the point is triangulated
from the other three, projected into that camera, and compared with the blob there. The median distance (px) is
reported before and after the alignment.

* about 0 %      nothing systematic to remove (a good calibration, or errors that are noise): leave the option off
* -20 % or more  a smooth, reproducible calibration error: try ``track.align_4cam: true`` and compare the tracks
* the tracking gain is smaller than this number says (on our benchmarks -30 to -75 % here meant 5 to 12 % lower velocity error)

Needs 4 cameras and at least a few hundred clean 4-camera points. Reads the run; writes nothing.

    uv run python scripts/align4cam_loco.py <run folder> [--frames 100]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_bench import _experiment  # noqa: E402

from openptv2.loco import pixels_to_flat, project_pixels  # noqa: E402
from openptv2.merge_refine import (  # noqa: E402
    eval_4cam_residual_field,
    fit_4cam_residual_field,
    triangulate_weighted,
)
from openptv2.orientation import point_positions  # noqa: E402
from openptv2.storage import RunStore, find_existing_store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run folder (parameters_Run1.yaml, cal/, res/run.zarr)")
    ap.add_argument("--frames", type=int, default=100, help="use the first N stored frames (default 100)")
    a = ap.parse_args()

    st = RunStore(find_existing_store(a.run), mode="r")
    frames = st.frames()[: a.frames]
    exp = _experiment(a.run, a.run / "parameters_Run1.yaml", frames[0], frames[-1])
    cals, cpar, vpar = list(exp.cals), exp.cpar, exp.vpar
    n_cam = len(cals)
    if n_cam < 4:
        print("needs 4 or more cameras")
        return 1

    def clean_points(f):
        pos, ids = st.read_correspondences(f, raw=True)
        ids = ids[:, :n_cam]
        tg = [np.asarray(st.root[f"targets/cam_{c}/frame_{f:06d}"], float) for c in range(n_cam)]
        ctr = np.full((len(pos), n_cam, 2), np.nan)
        shared = np.zeros((len(pos), n_cam), bool)
        for c in range(n_cam):
            s = np.flatnonzero((ids[:, c] >= 0) & (ids[:, c] < len(tg[c])))
            ctr[s, c] = tg[c][ids[s, c], 1:3]
            _, inv, cnt = np.unique(ids[s, c], return_inverse=True, return_counts=True)
            shared[s, c] = cnt[inv] >= 2
        ok = ((ids >= 0) & ~shared).all(1) & np.isfinite(pos[:, 0])
        return pos[ok], ctr[ok]

    data = [clean_points(f) for f in frames]
    fit, test = data[0::2], data[1::2]
    p_fit, c_fit = np.vstack([d[0] for d in fit]), np.vstack([d[1] for d in fit])
    p_te, c_te = np.vstack([d[0] for d in test]), np.vstack([d[1] for d in test])
    print(f"{len(p_fit)} clean 4-camera points to fit on, {len(p_te)} to test on ({len(frames)} frames)")
    if len(p_fit) < 100 or len(p_te) < 100:
        print("too few clean 4-camera points: alignment would not run (needs 100); nothing to test")
        return 1

    x4 = triangulate_weighted(c_fit, np.full((len(c_fit), n_cam), 0.01), cpar, cals, p_fit, n_iter=3, frozen_jacobian=True)
    ok = np.isfinite(x4[:, 0])
    field = fit_4cam_residual_field(x4[ok], c_fit[ok], cals, cpar)

    def tri(ctr, left_out, delta=None):
        flat = np.full((len(ctr), n_cam, 2), -1e10)
        for k in range(n_cam):
            if k != left_out:
                flat[:, k] = pixels_to_flat(ctr[:, k] - (0 if delta is None else delta[:, k]), cals[k], cpar)
        return np.asarray(point_positions(flat, cpar, cals, vpar, method="lsq")[0], float)

    raw_all, ali_all = [], []
    for c in range(n_cam):
        x3 = tri(c_te, c)
        e = np.hypot(*(c_te[:, c] - project_pixels(x3, cals[c], cpar)).T)
        x3a = tri(c_te, c, eval_4cam_residual_field(x3, field))
        d2 = eval_4cam_residual_field(x3a, field)
        ea = np.hypot(*((c_te[:, c] - d2[:, c]) - project_pixels(x3a, cals[c], cpar)).T)
        m = np.isfinite(e) & np.isfinite(ea)
        raw_all.append(e[m])
        ali_all.append(ea[m])
        print(f"camera {c + 1}: median {np.median(e[m]):.3f} -> {np.median(ea[m]):.3f} px")
    r, al = np.concatenate(raw_all), np.concatenate(ali_all)
    change = 100 * (np.median(al) / np.median(r) - 1)
    print(f"all cameras: median {np.median(r):.3f} -> {np.median(al):.3f} px ({change:+.1f} %), "
          f"90th percentile {np.percentile(r, 90):.3f} -> {np.percentile(al, 90):.3f} px")
    print("-> " + ("try track.align_4cam: true and compare the tracks" if change <= -20
                   else "little to gain: leave track.align_4cam off"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
