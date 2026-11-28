"""Where does the camera-subset alignment act?  Splits the link error of a tracked
synthetic-benchmark run (kept store: KEEP_STORE=1 synth_bench.py track ...) by whether
the camera set changes along the link.  Truth-based; see docs/camera-subset-alignment.md."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from openptv2.storage import RunStore, find_existing_store

S = Path(os.environ.get("SYNTH_BENCH_ROOT", "."))  # folder holding sb_s<scale>/{cases,runs}

def load(run):
    st = RunStore(find_existing_store(run), mode="r")
    P, N, C, F, R = [], [], [], [], []
    for f in sorted(st.linkage_frames("ptv_is")):
        p, c = st.read_correspondences(f)
        _, n, _ = st.read_linkage(f, "ptv_is")
        P.append(p); C.append(c >= 0); F.append(np.full(len(p), f)); N.append(np.asarray(n))
    return P, C, N, sorted(st.linkage_frames("ptv_is"))

def analyse(sc, case, align):
    cd = S / f"sb_s{sc}" / "cases" / case
    run = S / f"sb_s{sc}" / "runs" / case / f"two_phase+align_4cam={align}"
    info = json.loads((cd / "case.json").read_text()); k = int(info["k"])
    tr = np.load(cd / "truth.npz"); tid, tfr, tpos = tr["particle_id"], tr["frame"], tr["pos_mm"]
    P, C, N, frs = load(run)
    # truth per frame
    T = {int(f): (tpos[tfr == f], tid[tfr == f]) for f in np.unique(tfr)}
    TT = {f: cKDTree(v[0]) for f, v in T.items()}
    # global bias: median offset to nearest truth (as in evaluate_pred)
    off = []
    for p, f in zip(P, frs):
        d, j = TT[f].query(p); m = d < 0.6
        off.append(p[m] - T[f][0][j[m]])
    bias = np.median(np.vstack(off), axis=0)
    gid = []; terr = []
    for p, f in zip(P, frs):
        d, j = TT[f].query(p - bias); m = d < 0.4
        g = np.where(m, T[f][1][j], -1); gid.append(g)
        terr.append(np.where(m, d, np.nan))
    # position error vs number of cameras
    out = {"k": k}
    for nc in (2, 3, 4):
        v = np.concatenate([e[(c.sum(1) == nc)] for e, c in zip(terr, C)])
        out[f"poserr_{nc}cam"] = (float(np.sqrt(np.nanmean(v**2))) if np.isfinite(v).any() else np.nan,
                                  int(np.isfinite(v).sum()))
    # link errors
    cat = {"all4": [], "same_partial": [], "switch": []}
    for i, f in enumerate(frs[:-1]):
        if frs[i + 1] != f + 1: continue
        n = N[i]
        for r in np.flatnonzero(n >= 0):
            r2 = n[r]
            if r2 >= len(P[i + 1]): continue
            g1, g2 = gid[i][r], gid[i + 1][r2]
            if g1 < 0 or g1 != g2: continue
            cat_key = ("all4" if C[i][r].all() and C[i + 1][r2].all()
                       else "same_partial" if (C[i][r] == C[i + 1][r2]).all() else "switch")
            cat[cat_key].append((r, i, r2, g1))
    # need truth displacement: build id->pos dicts
    idx = {f: {int(g): p for p, g in zip(*T[f])} for f in T}
    res = {}
    for key, lst in cat.items():
        e = []; d = []
        for r, i, r2, g in lst:
            f = frs[i]
            a = P[i][r] - bias; b = P[i + 1][r2] - bias
            dt = idx[f + 1][g] - idx[f][g]
            e.append(np.linalg.norm((b - a) - dt)); d.append(np.linalg.norm(dt))
        e = np.array(e); d = np.array(d)
        res[key] = (len(e), float(np.sqrt(np.mean(e**2))) if len(e) else np.nan, float(np.mean(d)) if len(d) else np.nan)
    out["links"] = res
    return out

def case(k, d):
    return f"L1_d{d}_c0_k{k}_n{60 if k==1 else 40}_s0.08_a0.18_f0.05"
for label, sc, k, d in [("no cal error (x0)", 0, 1, 1), ("benchmark (x1)", 1, 1, 1), ("double (x2)", 2, 1, 1),
                        ("x1, 4-frame step", 1, 4, 1), ("x1, twice density", 1, 1, 2)]:
    print("==", label)
    for al in ("false", "true"):
        o = analyse(sc, case(k, d), al)
        L = o["links"]
        print(f"  align={al:5s} poserr(rms mm) 2cam %.3f(%d) 3cam %.3f(%d) 4cam %.3f(%d)" % (
            *o["poserr_2cam"], *o["poserr_3cam"], *o["poserr_4cam"]))
        tot = sum(v[0] for v in L.values())
        print("     link error rms mm [n, share, true step]: " + "  ".join(
            f"{kk}: {v[1]:.3f} [{v[0]}, {100*v[0]/tot:.0f}%, {v[2]:.2f}]" for kk, v in L.items()))
