"""Which two_phase parameters move the true error? Sobol indices on the truth benchmark (the branch's sensitivity tool, on the real tracker).

    uv run python scripts/study_differentiable/sobol_two_phase.py CASE [--n-base 32] [--workers 6]   (runs in SYNTH_BENCH_WORK)

Parameters: leaf_weight, max_gap, vfc_gate (vfc_mode=pre), vfc_radius, confirm_auto. Outputs per sample: vErrC (velocity error on the common
set) and yield. Saltelli sampling and the Saltelli-2010 estimator as in the branch's autoresearch/sensitivity.py (copied here, no torch)."""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import synth_bench as sb  # noqa: E402
from scipy.stats import qmc  # noqa: E402


def saltelli_sample(bounds, n_base, seed=0):
    """Saltelli scheme: A, B and the k matrices AB_i (A with column i from B); as in the branch's autoresearch/sensitivity.py."""
    k = len(bounds)
    unit = qmc.Sobol(d=2 * k, scramble=True, seed=seed).random(n_base)
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    A = lo + unit[:, :k] * (hi - lo); B = lo + unit[:, k:] * (hi - lo)
    AB = []
    for i in range(k):
        M = A.copy(); M[:, i] = B[:, i]; AB.append(M)
    return A, B, AB

NAMES = ["leaf_weight", "max_gap", "vfc_gate", "vfc_radius", "confirm_auto"]
BOUNDS = [(0.0, 3.0), (1.0, 3.0), (0.1, 1.0), (5.0, 15.0), (2.0, 8.0)]


def one(args):
    i, row, CASE = args
    lw, mg, gate, rad, ca = row
    label = f"two_phase+leaf_weight={lw:.3f}+max_gap={int(round(mg))}+vfc_mode=pre+vfc_gate={gate:.3f}+vfc_radius={rad:.2f}+confirm_auto={ca:.2f}"
    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()):
        sb.track(CASE, label)
    cd = sb.WORK / "cases" / CASE
    flow = sb.Flow()
    ref = dict(np.load(sb.WORK / "runs" / CASE / "two_phase" / "pred.npz"))
    ref_keys = sb.evaluate_pred(cd, ref, flow)["_keys"]
    run = sb.WORK / "runs" / CASE / label
    r = sb.evaluate_pred(cd, dict(np.load(run / "pred.npz")), flow, ref_keys=ref_keys)
    shutil.rmtree(run, ignore_errors=True)
    return i, float(r["vel_err_common"]), float(r["yield"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("case"); ap.add_argument("--n-base", type=int, default=32); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    A, B, AB = saltelli_sample(BOUNDS, a.n_base, seed=0)
    mats = [A, B] + AB
    rows = np.vstack(mats)
    out = np.full((len(rows), 2), np.nan)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, ve, y in ex.map(one, [(i, r, a.case) for i, r in enumerate(rows)], chunksize=1):
            out[i] = ve, y
            if i % 20 == 0:
                print(i, "/", len(rows), flush=True)
    np.savez(sb.WORK / f"sobol_{a.case}.npz", rows=rows, out=out)
    n = a.n_base; k = len(BOUNDS)
    for j, name in enumerate(["vErrC", "yield"]):
        f = out[:, j].reshape(k + 2, n)
        fA, fB, fAB = f[0], f[1], f[2:]
        var = np.concatenate([fA, fB]).var()
        print(f"--- {name}: mean {np.nanmean(out[:, j]):.4f}  sd {np.nanstd(out[:, j]):.4f}  best {np.nanmin(out[:, j]) if j == 0 else np.nanmax(out[:, j]):.4f}")
        for i, nm in enumerate(NAMES):
            s1 = np.mean(fB * (fAB[i] - fA)) / var
            st = 0.5 * np.mean((fA - fAB[i]) ** 2) / var
            print(f"  {nm:14s} S1 {s1:+.2f}   ST {st:.2f}")


if __name__ == "__main__":
    main()
