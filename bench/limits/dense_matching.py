# ruff: noqa
"""Correspondences on dense random scenes: matches, time and peak memory.

    uv run python bench/limits/dense_matching.py <out.json> [eps0_mm] [n1 n2 ...]
    uv run python bench/limits/dense_matching.py --compare <a.json> <b.json>

Random 3D points in the observed volume of test_data/tracking_synthetic,
projected into its 4 cameras with 0.1 px noise; a camera sees only the points
that fall on its sensor. Each point count runs in its own process, so that the
peak memory (ru_maxrss) is that of one run. The output holds every match
(target index per camera and its correlation), so two versions of the code
can be compared exactly with --compare, and the share of true particles found
with all 4 cameras right.

Made for plan item 3 of docs/plans/2026-12-04-beyond-20k-targets.md (how the
epipolar candidates are stored); see there for the numbers.
"""
import json, resource, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "test_data" / "tracking_synthetic"


def run_one(n, eps0, seed=0):
    from openptv2.algorithms.calibration import Calibration
    from openptv2.algorithms.correspondences import correct_frame, correspondences
    from openptv2.algorithms.imgcoord import img_coord
    from openptv2.algorithms.parameters import ControlPar, VolumePar
    from openptv2.algorithms.tracking_frame_buf import Frame
    from openptv2.algorithms.trafo import metric_to_pixel

    cpar = ControlPar.from_yaml(str(DATA / "parameters_Run1.yaml"))
    vpar = VolumePar.from_yaml(str(DATA / "parameters_Run1.yaml"))
    vpar.eps0 = eps0
    cals = [
        Calibration.from_file(str(DATA / f"cal/cam{c + 1}.tif.ori"), str(DATA / f"cal/cam{c + 1}.tif.addpar"))
        for c in range(4)
    ]
    rng = np.random.default_rng(seed)
    pts = np.column_stack([
        rng.uniform(-40, 40, n), rng.uniform(-30, 30, n), rng.uniform(-20, 20, n)
    ])
    per_cam = []
    for cam in range(4):
        proj = []
        for pid in range(n):
            mx, my = img_coord(pts[pid], cals[cam], cpar.mm)
            x, y = metric_to_pixel(mx, my, cpar)
            x += rng.normal(0, 0.1)
            y += rng.normal(0, 0.1)
            if 0 <= x < cpar.imx and 0 <= y < cpar.imy:
                proj.append((pid, x, y))
        proj.sort(key=lambda t: t[2])
        per_cam.append(proj)
    frm = Frame(4, max(len(p) for p in per_cam))
    truth = []
    for cam, proj in enumerate(per_cam):
        frm.num_targets[cam] = len(proj)
        truth.append(np.array([pid for pid, _, _ in proj]))
        for pnr, (pid, x, y) in enumerate(proj):
            t = frm.targets[cam][pnr]
            t.pnr, t.x, t.y, t.n, t.nx, t.ny, t.sumg = pnr, x, y, 100, 10, 10, 1000

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    corrected = correct_frame(frm, cals, cpar, 0.0001)
    con, counts = correspondences(frm, corrected, vpar, cpar, cals)
    dt = time.perf_counter() - t0
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KB on Linux

    total = int(sum(counts))
    p = np.array([[int(tup.p[c]) for c in range(4)] for tup in con[:total]], dtype=np.int64).reshape(-1, 4)
    corr = np.array([float(tup.corr) for tup in con[:total]])
    # matches as pnr, and the true particle behind each, for the share found
    pnr = np.full_like(p, -1)
    for c in range(4):
        ok = p[:, c] >= 0
        pnr[ok, c] = [corrected[c][i].pnr for i in p[ok, c]]
    right = 0
    for row in pnr[: counts[0]]:
        pids = {int(truth[c][row[c]]) for c in range(4)}
        right += len(pids) == 1
    in_all = len(set.intersection(*[set(t.tolist()) for t in truth]))
    return {
        "n": n, "eps0": eps0, "targets": [len(t) for t in truth],
        "match_counts": [int(x) for x in counts], "time_s": dt,
        "peak_rss_mb": rss1 * scale / 2**20, "rss_growth_mb": (rss1 - rss0) * scale / 2**20,
        "quads_right": right, "points_in_all_cams": in_all,
        "found": right / max(in_all, 1),
        "p": pnr.tolist(), "corr": corr.tolist(),
    }


def compare(a, b):
    A = {r["n"]: r for r in json.loads(Path(a).read_text())}
    B = {r["n"]: r for r in json.loads(Path(b).read_text())}
    same = True
    for n in sorted(set(A) & set(B)):
        ra, rb = A[n], B[n]
        eq = ra["p"] == rb["p"] and np.allclose(ra["corr"], rb["corr"], rtol=1e-12, atol=0)
        same &= eq
        print(f"n={n:6d}  matches {'identical' if eq else 'DIFFER'}  "
              f"counts {ra['match_counts']} / {rb['match_counts']}  "
              f"time {ra['time_s']:.2f} / {rb['time_s']:.2f} s  "
              f"memory growth {ra['rss_growth_mb']:.0f} / {rb['rss_growth_mb']:.0f} MB  "
              f"found {ra['found']:.3f} / {rb['found']:.3f}")
    return same


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    if sys.argv[1] == "--one":
        print(json.dumps(run_one(int(sys.argv[2]), float(sys.argv[3]))))
        sys.exit(0)
    out = Path(sys.argv[1])
    eps0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.006
    ns = [int(x) for x in sys.argv[3:]] or [1000, 4000, 10000, 20000]
    results = []
    for n in ns:
        r = subprocess.run([sys.executable, __file__, "--one", str(n), str(eps0)],
                           capture_output=True, text=True, check=True)
        res = json.loads(r.stdout.strip().splitlines()[-1])
        print(f"n={n:6d} targets/cam {res['targets']}  counts {res['match_counts']}  "
              f"{res['time_s']:.2f} s  memory growth {res['rss_growth_mb']:.0f} MB  found {res['found']:.3f}",
              flush=True)
        results.append(res)
    out.write_text(json.dumps(results))
