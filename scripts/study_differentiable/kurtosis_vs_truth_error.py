"""Does the acceleration-kurtosis error (the branch's physics loss term) rank trackers like the true error does?

    uv run python scripts/study_differentiable/kurtosis_vs_truth_error.py CASE [CASE ...]    (runs in SYNTH_BENCH_WORK)

For every finished tracker run of a benchmark case: the acceleration kurtosis K_a of its tracks (Savitzky-Golay, window 7,
order 2, tracks of 15+ points, truth-free), its difference to the K_a of the true trajectories, and the benchmark's true
errors (vErrC, aErr, yield). Then the rank correlation between |dKa| and each error."""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import synth_bench as sb  # noqa: E402


def kurt(frame, pos, tid, minlen=15, win=7):
    o = np.lexsort((frame, tid)); f, p, t = frame[o], pos[o], tid[o]
    cut = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1, len(t)]
    acc = []
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a < minlen or np.any(np.diff(f[a:b]) != 1):
            continue
        acc.append(savgol_filter(p[a:b], win, 2, deriv=2, axis=0))
    if not acc:
        return np.nan
    a = np.concatenate(acc).ravel()
    return float(np.mean(a ** 4) / np.mean(a ** 2) ** 2)


for case in sys.argv[1:]:
    cd = sb.WORK / "cases" / case
    tr = np.load(cd / "truth.npz")
    ka_true = kurt(tr["frame"], tr["pos_mm"], tr["particle_id"])
    flow = sb.Flow()
    ref = dict(np.load(sb.WORK / "runs" / case / "two_phase" / "pred.npz"))
    ref_keys = sb.evaluate_pred(cd, ref, flow)["_keys"]
    rows = []
    for d in sorted((sb.WORK / "runs" / case).iterdir()):
        f = d / "pred.npz"
        if not f.exists():
            continue
        pred = dict(np.load(f))
        r = sb.evaluate_pred(cd, pred, flow, ref_keys=ref_keys)
        ka = kurt(pred["frame"], pred["pos"], pred["trajid"])
        rows.append((d.name, ka, abs(ka - ka_true), r["vel_err_common"], r["acc_err_rel"] if "acc_err_rel" in r else r.get("acc_err", np.nan), r["yield"]))
    print(f"##### {case}   true Ka {ka_true:.2f}")
    print(f"{'tracker':72s} {'Ka':>7} {'|dKa|':>7} {'vErrC':>7} {'aErr':>8} {'yield':>6}")
    for n, ka, dk, ve, ae, y in sorted(rows, key=lambda x: x[3]):
        print(f"{n[:72]:72s} {ka:7.2f} {dk:7.2f} {ve:7.4f} {ae:8.2f} {y:6.3f}")
    a = np.array([[r[2], r[3], r[4], r[5]] for r in rows], float)
    ok = np.isfinite(a).all(1)
    for j, name in ((1, "vErrC"), (2, "aErr")):
        print(f"Spearman(|dKa|, {name}) = {spearmanr(a[ok, 0], a[ok, j])[0]:+.2f}   (n={ok.sum()})")
