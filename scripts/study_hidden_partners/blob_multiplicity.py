"""Single or merged?  What do the blob-table cues (mass, pixel count, extent, local density) tell, on the
rendered case L2 where blobs come from the real image pipeline.  Labels: truth projections assigned to targets."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # synth_bench, joint_bounds
sys.path.insert(0, str(HERE))
import joint_bounds as jb
import synth_bench as sb
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels

case = sys.argv[1] if len(sys.argv) > 1 else "L2_d1_c0_k1_n200"
f0, nf = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (50, 12)
cd = sb.WORK / "cases" / case
import json

info = json.loads((cd / "case.json").read_text())
exp = sb._experiment(cd, cd / "parameters_Run1.yaml", 1, info["n_out"])
cpar, cals = exp.cpar, list(exp.cals); C = len(cals)
from openptv2.storage import RunStore

store = RunStore(cd / "res" / "run.zarr", mode="r")
tr = np.load(cd / "truth.npz"); pid, fr, pos = tr["particle_id"], tr["frame"], tr["pos_mm"]

def auc(score, y):
    """P(score of a positive > score of a negative), ties 0.5"""
    from scipy.stats import rankdata
    r = rankdata(score); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

rows = []
off = np.zeros((C, 2))
for it in range(2):                              # estimate the camera offsets, then label
    res = [[] for _ in range(C)]
    for f in range(f0, f0 + nf):
        idx = np.flatnonzero(fr == f); raws = jb.raw_targets(store, f, C)
        for c in range(C):
            px = project_pixels(pos[idx], cals[c], cpar) + off[c]
            t = raws[c]; tree = cKDTree(t[:, 1:3]); d, j = tree.query(px)
            ok = d < 2.5; res[c].append((t[j[ok], 1:3] - px[ok]))
    if it == 0:
        off = np.array([np.median(np.vstack(r), axis=0) for r in res])
print("camera offsets (px):", np.round(off, 3).tolist())

# --- labels, and per-particle target tables for the cross-camera and temporal cues (truth links = upper bound) ---
frames = list(range(f0 - 1, f0 + nf + 1))
tgt_of = {}        # (f, c) -> dict pid -> target index
tabs = {}          # (f, c) -> target array
for f in frames:
    idx = np.flatnonzero(fr == f); raws = jb.raw_targets(store, f, C)
    for c in range(C):
        t = raws[c]; px = project_pixels(pos[idx], cals[c], cpar) + off[c]
        tree = cKDTree(t[:, 1:3]); d, j = tree.query(px)
        rad = np.maximum(1.5, 0.5 * np.maximum(t[j, 4], t[j, 5]) + 1.0); ok = d <= rad
        tgt_of[(f, c)] = {int(pid[i]): int(jj) for i, jj, o in zip(idx, j, ok) if o}
        tabs[(f, c)] = t
cam_gain = [np.median(np.log(np.maximum(np.concatenate([tabs[(f, c)][:, 6] for f in frames]), 1))) for c in range(C)]
X, Y, XC, XT = [], [], [], []
for f in range(f0, f0 + nf):
    for c in range(C):
        t = tabs[(f, c)]; tree = cKDTree(t[:, 1:3])
        m = np.zeros(len(t), int); occ = [[] for _ in range(len(t))]
        for p, jj in tgt_of[(f, c)].items():
            m[jj] += 1; occ[jj].append(p)
        dens = np.array([len(x) - 1 for x in tree.query_ball_point(t[:, 1:3], 20.0)])
        dens40 = np.array([len(x) - 1 for x in tree.query_ball_point(t[:, 1:3], 40.0)])
        lg = np.log(np.maximum(t[:, 6], 1))
        exc = np.full(len(t), np.nan); tmp = np.full(len(t), np.nan)
        for jj in np.flatnonzero(m >= 1):
            best_exc, best_n = np.nan, -1
            for p in occ[jj]:
                others = [lg_o for c2 in range(C) if c2 != c and p in tgt_of[(f, c2)] for lg_o in [np.log(max(tabs[(f, c2)][tgt_of[(f, c2)][p], 6], 1)) - cam_gain[c2]]]
                if len(others) > best_n:
                    best_n = len(others)
                    best_exc = (lg[jj] - cam_gain[c]) - min(others) if others else np.nan
            exc[jj] = best_exc
            ch = []
            for p in occ[jj]:
                for f2 in (f - 1, f + 1):
                    if p in tgt_of[(f2, c)]:
                        ch.append(abs(np.log(max(tabs[(f2, c)][tgt_of[(f2, c)][p], 6], 1)) - lg[jj]))
            tmp[jj] = max(ch) if ch else np.nan
        feat = np.column_stack([lg, t[:, 3], t[:, 4], t[:, 5], dens, dens40, t[:, 1], t[:, 2]])
        X.append(feat); Y.append(m); XC.append(exc); XT.append(tmp)
X = np.vstack(X); Y = np.concatenate(Y); XC = np.concatenate(XC); XT = np.concatenate(XT)
print(f"{case} frames {f0}..{f0+nf-1}: {len(Y)} targets;  occupants 0: {np.mean(Y==0):.3f}  1: {np.mean(Y==1):.3f}  2: {np.mean(Y==2):.3f}  3+: {np.mean(Y>=3):.3f}")
keep = Y >= 1                                     # drop false targets for the single-vs-merged question
Xk, Yk = X[keep], (Y[keep] >= 2).astype(int); XCk, XTk = XC[keep], XT[keep]
names = ["ln mass", "n pixels", "nx", "ny", "density r=20", "density r=40", "x", "y"]
print(f"merged share among real targets: {Yk.mean():.3f}")
print("single AUC  (merged vs single):")
for k, nm in enumerate(names[:6]):
    print(f"   {nm:14s} {auc(Xk[:, k], Yk):.3f}")
# derived: shape relative to what a single particle of that mass looks like
lm = Xk[:, 0]; bins = np.quantile(lm, np.linspace(0, 1, 21)); bi = np.clip(np.searchsorted(bins, lm) - 1, 0, 19)
single = Yk == 0
def rel(col):
    med = np.array([np.median(col[(bi == b) & single]) for b in range(20)])
    return np.log(np.maximum(col, 0.5) / np.maximum(med[bi], 0.5))
r_n, r_nx, r_ny = rel(Xk[:, 1]), rel(Xk[:, 2]), rel(Xk[:, 3])
aspect = np.abs(np.log(np.maximum(Xk[:, 2], 1) / np.maximum(Xk[:, 3], 1)))
meang = lm - np.log(np.maximum(Xk[:, 1], 1))
for nm, v in [("n vs single of same mass", r_n), ("nx vs single of same mass", r_nx), ("ny vs single of same mass", r_ny), ("|ln nx/ny|", aspect), ("ln mean grey", -meang)]:
    print(f"   {nm:26s} {auc(v, Yk):.3f}")
# logistic regression on the cues
def design(sel):
    F = np.column_stack([lm, lm ** 2, r_n, r_nx, r_ny, aspect, Xk[:, 4], Xk[:, 5], np.log1p(Xk[:, 4])])[:, sel]
    mu, sd = F.mean(0), F.std(0) + 1e-9
    return (F - mu) / sd
def fit_eval(sel, label):
    F = design(sel); n = len(Yk); rng = np.random.default_rng(0); perm = rng.permutation(n); tr_i, te_i = perm[: n // 2], perm[n // 2:]
    A = np.column_stack([np.ones(n), F])
    def nll(w, idx): z = A[idx] @ w; return np.sum(np.logaddexp(0, z) - Yk[idx] * z) + 0.5 * 1e-3 * np.sum(w[1:] ** 2)
    w = minimize(nll, np.zeros(A.shape[1]), args=(tr_i,), method="L-BFGS-B").x
    z = A[te_i] @ w; print(f"   {label:48s} AUC {auc(z, Yk[te_i]):.3f}")
    return w
print("logistic regression, held-out half:")
fit_eval([0, 1], "mass only")
fit_eval([0, 1, 2, 3, 4, 5], "mass + shape-vs-mass (n, nx, ny, aspect)")
fit_eval([0, 1, 6, 7, 8], "mass + local density")
fit_eval([0, 1, 2, 3, 4, 5, 6, 7, 8], "mass + shape + density")

print("\ncross-camera and temporal cues (truth links = upper bound):")
okc = np.isfinite(XCk); okt = np.isfinite(XTk)
print(f"   cross-camera excess available for {okc.mean():.1%} of the real targets; AUC {auc(XCk[okc], Yk[okc]):.3f}  (static mass AUC on the same subset: {auc(Xk[okc, 0], Yk[okc]):.3f}, n pixels: {auc(Xk[okc, 1], Yk[okc]):.3f})")
print(f"   temporal mass jump available for {okt.mean():.1%}; AUC {auc(XTk[okt], Yk[okt]):.3f}  (static n pixels on that subset: {auc(Xk[okt, 1], Yk[okt]):.3f})")
both = okc & okt
Z = np.column_stack([lm, lm ** 2, r_n, r_nx, r_ny, aspect, np.log1p(Xk[:, 4]), XCk, XTk])[both]
Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-9); yb = Yk[both]
def lr(cols, label):
    n = len(yb); rng = np.random.default_rng(0); perm = rng.permutation(n); a_, b_ = perm[: n // 2], perm[n // 2:]
    A = np.column_stack([np.ones(n), Zs[:, cols]])
    def f_(w, i):
        return np.sum(np.logaddexp(0, A[i] @ w) - yb[i] * (A[i] @ w)) + 0.5e-3 * np.sum(w[1:] ** 2)
    w = minimize(f_, np.zeros(A.shape[1]), args=(a_,), method="L-BFGS-B").x
    print(f"   {label:52s} AUC {auc(A[b_] @ w, yb[b_]):.3f}")
print(f"on the {both.mean():.1%} of targets with both links:")
lr([0, 1, 2, 3, 4, 5, 6], "static: mass + shape + density")
lr([0, 1, 2, 3, 4, 5, 6, 7], "static + cross-camera excess")
lr([0, 1, 2, 3, 4, 5, 6, 8], "static + temporal jump")
lr([0, 1, 2, 3, 4, 5, 6, 7, 8], "static + cross-camera + temporal")
