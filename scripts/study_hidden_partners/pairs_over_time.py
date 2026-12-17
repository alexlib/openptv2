"""Hidden partners from pairs over time (docs/plans/archive/2026-11-29-hidden-partners-pairs-over-time.md).

Do 2-view births, confirmed over 3 frames, tell true particles from false crossings?  Oracle leftover targets (the
other occupants of a shared blob are known exactly), real blob centres and noise, every epipolar-consistent pair
as a hypothesis (edges.py), labelled by truth.  Sections A..H of the plan are the blocks of this script.

    uv run python scripts/study_hidden_partners/pairs_over_time.py CASE FIRST_FRAME N_FRAMES [NOISE_PX]
    e.g. L1_d4_c0_k1_n150_s0.08_a0.18_f0.05 70 8

Needs the benchmark cases and a two_phase run (SYNTH_BENCH_WORK, see scripts/synth_bench.py)."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # synth_bench, joint_bounds
sys.path.insert(0, str(HERE))
import joint_bounds as jb
import synth_bench as sb
from scipy.spatial import cKDTree

from openptv2.loco import pixels_to_flat, project_pixels
from openptv2.orientation import point_positions


def triangulate_pixels(obs, cals, cpar, vpar):
    flat = np.full(obs.shape, -1e10)          # the matcher's 'camera unused' sentinel
    for c in range(obs.shape[1]):
        ok = np.isfinite(obs[:, c, 0])
        if ok.any():
            flat[ok, c] = pixels_to_flat(obs[ok, c], cals[c], cpar)
    return np.asarray(point_positions(flat, cpar, cals, vpar, method="lsq")[0], float)

case, f_first, n_frames = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
NOISE_K = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
_rng = np.random.default_rng(5)
cd, info, exp, store, tr = jb.case_setup(case)
cpar, cals, vpar = exp.cpar, list(exp.cals), exp.vpar
C = len(cals)
pid, fr, pos, amp, bt = tr["particle_id"], tr["frame"], tr["pos_mm"], tr["amp"].astype(float), tr["blob_tid"]
key = pid.astype(np.int64) * 100000 + fr
pred = dict(np.load(sb.WORK / "runs" / case / "two_phase" / "pred.npz"))
res = sb.evaluate_pred(cd, pred, sb.Flow())
miss = ~np.isin(key, res["_keys"])
print(f"{case}: frames {f_first}..{f_first + n_frames - 1}; two_phase found {1 - miss.mean():.3f}", flush=True)

# per-camera offset between processing-calibration projections and blob centres (clean blobs of one frame)
f0 = f_first
idx = np.flatnonzero(fr == f0); raws0 = jb.raw_targets(store, f0, C)
off = np.zeros((C, 2)); resid = []
for c in range(C):
    ii = idx[bt[idx, c] >= 0]; b = bt[ii, c]
    u, cnt = np.unique(b, return_counts=True); alone = ii[np.isin(b, u[cnt == 1])]
    d = raws0[c][bt[alone, c], 1:3] - project_pixels(pos[alone], cals[c], cpar)
    off[c] = np.median(d, axis=0); resid.append(np.linalg.norm(d - off[c], axis=1))
print("camera offset (px):", np.round(off, 3).tolist(), " rms of clean blobs about it: %.3f px" % np.sqrt(np.mean(np.concatenate(resid) ** 2)), flush=True)

def frame_candidates(f):
    idx = np.flatnonzero(fr == f); raws = jb.raw_targets(store, f, C)
    rows, orig = [], []
    for c in range(C):
        ii = idx[bt[idx, c] >= 0]; b = bt[ii, c]
        px = project_pixels(pos[ii], cals[c], cpar) + off[c] + _rng.normal(0, NOISE_K, (len(ii), 2))
        o = np.argsort(b, kind="stable"); ii, b, px = ii[o], b[o], px[o]
        ub, st, cn = np.unique(b, return_index=True, return_counts=True)
        out, org = [], []
        for k in range(len(ub)):
            sl = slice(st[k], st[k] + cn[k]); occ = ii[sl]; unk = miss[occ]
            if not unk.any():
                continue
            a = amp[occ]; raw = raws[c][ub[k]]
            num = a.sum() * raw[1:3] - (a[~unk, None] * px[sl][~unk]).sum(0)
            R = a[unk].sum(); u = num / R
            out.append([0, u[0], u[1], raw[3], raw[4], raw[5], raw[6] * R / a.sum(), -1])
            org.append(tuple(int(p) for p in pid[occ[unk]]))
        arr = np.array(out, float).reshape(-1, 8); o = np.argsort(arr[:, 2], kind="stable")
        rows.append(arr[o]); orig.append([org[i] for i in o])
    t0 = time.time()
    ids3, cc, sat = jb.pool_frame(rows, cpar, cals, vpar, with_pairs=False)       # triples and quads
    ids3 = ids3[(ids3 >= 0).sum(1) >= 3]
    from edges import pool_edges
    ca, cb, ia, ib, qq, sat2, _ = pool_edges(rows, cpar, cals, vpar)               # EVERY consistent pair
    ids2 = np.full((len(ca), C), -1, np.int32); ids2[np.arange(len(ca)), ca] = ia; ids2[np.arange(len(ca)), cb] = ib
    ids = np.vstack([ids3, ids2]); sat = sat + sat2
    ncam = (ids >= 0).sum(1)
    obs = np.full((len(ids), C, 2), np.nan)
    tid = np.full(len(ids), -1)     # true particle if every used view comes from that one particle
    for m in range(len(ids)):
        og = set()
        for c in range(C):
            if ids[m, c] >= 0:
                obs[m, c] = rows[c][ids[m, c], 1:3]; og.add(orig[c][ids[m, c]])
        if len(og) == 1:
            t = next(iter(og))
            if len(t) == 1:
                tid[m] = t[0]
    P = triangulate_pixels(obs, cals, cpar, vpar) if len(ids) else np.zeros((0, 3))
    mass = np.full(ids.shape, np.nan); d20 = np.full(ids.shape, np.nan); d40 = np.full(ids.shape, np.nan)
    for c in range(C):
        tr_c = cKDTree(raws[c][:, 1:3])
        a20 = np.array([len(x) - 1 for x in tr_c.query_ball_point(rows[c][:, 1:3], 20.0)]); a40 = np.array([len(x) - 1 for x in tr_c.query_ball_point(rows[c][:, 1:3], 40.0)])
        ok = ids[:, c] >= 0
        mass[ok, c] = rows[c][ids[ok, c], 6]; d20[ok, c] = a20[ids[ok, c]]; d40[ok, c] = a40[ids[ok, c]]
    return dict(f=f, ncam=ncam, tid=tid, P=P, ids=ids, orig=orig, mass=mass, d20=d20, d40=d40, sat=sat, n_targets=[len(r) for r in rows], t=time.time() - t0)

cands = {}
for f in range(f_first, f_first + n_frames):
    cands[f] = frame_candidates(f)
    d = cands[f]
    if f == f_first: print(f"frame {f}: leftover targets/cam {d['n_targets']}, hypotheses {len(d['ncam'])} "
                        f"(2cam {np.sum(d['ncam']==2)}, 3cam {np.sum(d['ncam']==3)}, 4cam {np.sum(d['ncam']==4)}), "
                        f"saturated lists {d['sat']}, {d['t']:.1f}s", flush=True)
# ---- scoring -------------------------------------------------------------
tpos = {(int(p), int(f)): x for p, f, x in zip(pid, fr, pos)}
frames = sorted(cands)
inner = frames[1:-1]
n_missed = sum(int(np.sum(miss[fr == f])) for f in inner)
print(f"\nmissed particles in the scored frames: {n_missed}")
# bias between truth and the processing calibration, from the true hypotheses
bias_l = [cands[f]['P'][m] - tpos[(int(cands[f]['tid'][m]), f)] for f in inner for m in np.flatnonzero(cands[f]['tid'] >= 0)[:200]]
bias = np.median(np.vstack(bias_l), axis=0)
miss_tree = {f: cKDTree(pos[(fr == f) & miss]) for f in inner}
for f in inner:
    cands[f]['d_near'] = miss_tree[f].query(cands[f]['P'] - bias)[0] if len(cands[f]['P']) else np.zeros(0)
def report(name, sel):
    """sel: dict frame -> boolean mask of the hypotheses kept"""
    kept = sum(int(sel[f].sum()) for f in inner)
    true = sum(int(np.sum(sel[f] & (cands[f]['tid'] >= 0))) for f in inner)
    ghost = sum(int(np.sum(sel[f] & (cands[f]['tid'] < 0) & (cands[f]['d_near'] > 0.5))) for f in inner)
    found = sum(len(np.unique(cands[f]['tid'][sel[f] & (cands[f]['tid'] >= 0)])) for f in inner)
    print(f"{name:50s} kept {kept:7d} true {true / max(kept,1):5.1%}  pure ghosts {ghost / max(kept,1):5.1%} ({ghost / len(inner):6.0f}/frame)  missed found {found / n_missed:5.1%}")
    return found
report("single frame, >=3 views (today's births)", {f: cands[f]['ncam'] >= 3 for f in inner})
report("single frame, exactly 2 views", {f: cands[f]['ncam'] == 2 for f in inner})
report("single frame, >=2 views (all)", {f: cands[f]['ncam'] >= 2 for f in inner})

CAP = 150
def confirm(vmax, tol, which):
    out = {}
    for i, f in enumerate(frames):
        d = cands[f]; m = which(d['ncam'])
        if f not in inner:
            continue
        a, b, c = cands[f - 1], d, cands[f + 1]
        ta = cKDTree(a['P']) if len(a['P']) else None; tc = cKDTree(c['P']) if len(c['P']) else None
        ok = np.zeros(len(b['P']), bool)
        if ta is not None and tc is not None:
            for j in np.flatnonzero(m):
                ia = ta.query_ball_point(b['P'][j], vmax)[:CAP]; ic = tc.query_ball_point(b['P'][j], vmax)[:CAP]
                if not ia or not ic:
                    continue
                A = a['P'][ia][:, None, :]; Cc = c['P'][ic][None, :, :]
                if np.min(np.linalg.norm(Cc - 2 * b['P'][j] + A, axis=2)) <= tol:
                    ok[j] = True
        out[f] = ok
    return out

cv2 = confirm(0.5, 0.2, lambda n: n == 2)
report("2-view, constant-velocity confirmed (0.2 mm)", cv2)
sel3 = {f: cands[f]['ncam'] >= 3 for f in inner}

# ---- D1: what are the pure ghosts that survive? --------------------------------------------
sep, merged_n, same_n = [], 0, 0
for f in inner:
    d = cands[f]; ok = cv2[f] & (d['tid'] < 0) & (d['d_near'] > 0.5)
    for m in np.flatnonzero(ok):
        og = [d['orig'][c][d['ids'][m, c]] for c in range(C) if d['ids'][m, c] >= 0]
        if any(len(o) > 1 for o in og):
            merged_n += 1
        elif len(set(og)) == 1:
            same_n += 1
        else:
            p, q = og[0][0], og[1][0]
            if (int(p), f) in tpos and (int(q), f) in tpos:
                sep.append(np.linalg.norm(tpos[(int(p), f)] - tpos[(int(q), f)]))
sep = np.array(sep)
nn = np.median([cKDTree(pos[(fr == f) & miss]).query(pos[(fr == f) & miss], k=2)[0][:, 1] for f in inner[:1]][0])
print(f"\nsurviving pure ghosts: {len(sep) + merged_n + same_n}; from two different single particles {len(sep)}, involving a merged leftover {merged_n}")
if len(sep):
    print(f"  separation of the two parent particles: median {np.median(sep):.2f} mm, 25% {np.percentile(sep,25):.2f}, 75% {np.percentile(sep,75):.2f}; "
          f"median nearest-neighbour spacing of the missed particles {nn:.2f} mm")

# ---- C2: neighbour-flow prediction instead of constant velocity ---------------------------------
def pos_of(f):
    m = fr == f; o = np.argsort(pid[m]); return pid[m][o], pos[m][o]
P_f = {f: pos_of(f) for f in range(frames[0] - 1, frames[-1] + 2) if (fr == f).any()}
def disp(f, other):          # displacement of the found particles of frame f to frame `other`
    m = (fr == f) & ~miss; ids_f, xyz_f = pid[m], pos[m]
    ids_o, xyz_o = P_f[other]
    j = np.searchsorted(ids_o, ids_f); j = np.clip(j, 0, len(ids_o) - 1)
    ok = ids_o[j] == ids_f
    d = np.where(ok[:, None], xyz_o[j] - xyz_f, np.nan)
    return xyz_f, d
K = 8
def flow_confirm(tol, noise=0.0, which=lambda n: n == 2, two_sided=True):
    out = {}
    rng = np.random.default_rng(1)
    for f in inner:
        d = cands[f]; P = d['P']
        xyz, vf = disp(f, f + 1); _, vbk = disp(f, f - 1)     # vbk = position(t-1) - position(t)
        tree = cKDTree(xyz); _, nb = tree.query(P - bias, k=K)
        vf_h = np.nanmean(vf[nb], axis=1); vb_h = np.nanmean(vbk[nb], axis=1)
        if noise:
            vf_h = vf_h * (1 + noise * rng.standard_normal((len(P), 1)))
            vb_h = vb_h * (1 + noise * rng.standard_normal((len(P), 1)))
        dn = cKDTree(cands[f + 1]['P']).query(P + vf_h, distance_upper_bound=tol)[0] if len(cands[f + 1]['P']) else np.full(len(P), np.inf)
        dp = cKDTree(cands[f - 1]['P']).query(P + vb_h, distance_upper_bound=tol)[0] if len(cands[f - 1]['P']) else np.full(len(P), np.inf)
        ok = np.isfinite(dn) & (np.isfinite(dp) if two_sided else True)
        out[f] = ok & which(d['ncam'])
    return out
print()
for tol in (0.05, 0.1, 0.2):
    report(f"2-view, neighbour-flow prediction (+-{tol} mm)", flow_confirm(tol))
report("2-view, neighbour-flow, 10% velocity error (0.1 mm)", flow_confirm(0.1, noise=0.1))
f1 = flow_confirm(0.1)
report("UNION: >=3 views one frame + 2-view flow (0.1)", {f: sel3[f] | f1[f] for f in inner})
report(">=3-view, neighbour-flow (0.1 mm)", flow_confirm(0.1, which=lambda n: n >= 3))

# ---- C3: only resolvable leftovers (exactly one unknown particle in the blob) ----------------
print("\n--- resolvable leftovers only (every used view has exactly one unknown occupant) ---")
share_single = []
for f in inner:
    o = cands[f]['orig']; share_single.append(np.mean([len(t) == 1 for c in range(C) for t in o[c]]))
print(f"share of leftover targets that are single-occupant: {np.mean(share_single):.1%}")
for f in inner:
    d = cands[f]; ok = np.ones(len(d['ncam']), bool)
    for c in range(C):
        used = d['ids'][:, c] >= 0
        single = np.array([len(t) == 1 for t in d['orig'][c]])
        ok &= ~used | single[np.clip(d['ids'][:, c], 0, None)]
    d['single'] = ok
report("single-occupant only: >=3 views one frame", {f: sel3[f] & cands[f]['single'] for f in inner})
report("single-occupant only: all pairs one frame", {f: (cands[f]['ncam'] == 2) & cands[f]['single'] for f in inner})
fl = flow_confirm(0.1); fl05 = flow_confirm(0.05)
report("single-occupant only: pairs + flow (0.1)", {f: fl[f] & cands[f]['single'] for f in inner})
report("single-occupant only: pairs + flow (0.05)", {f: fl05[f] & cands[f]['single'] for f in inner})
report("single-occupant only: union births + flow (0.1)", {f: (sel3[f] | fl[f]) & cands[f]['single'] for f in inner})
# the ceiling for this restricted pool: missed particles that have >=2 views in single-occupant blobs
cnt = 0
for f in inner:
    m = (fr == f) & miss; ii = np.flatnonzero(m)
    if not len(ii): continue
    nsingle = np.zeros(len(ii), int)
    for c in range(C):
        ok = bt[ii, c] >= 0
        # blob has exactly one unknown occupant
        unk_blob = {}
        for r in np.flatnonzero((fr == f) & miss & (bt[:, c] >= 0)):
            unk_blob[bt[r, c]] = unk_blob.get(bt[r, c], 0) + 1
        nsingle += np.array([ok[k] and unk_blob.get(bt[ii[k], c], 0) == 1 for k in range(len(ii))], int)
    cnt += int(np.sum(nsingle >= 2))
print(f"missed particles with >=2 single-occupant views (ceiling of this pool): {cnt / n_missed:.1%} of missed")

# ---- D: exclusivity and brightness on the resolvable, flow-confirmed pool -----------------------------
def flow_scores(tol):
    out = {}
    for f in inner:
        d = cands[f]; P = d['P']
        xyz, vf = disp(f, f + 1); _, vbk = disp(f, f - 1)
        _, nb = cKDTree(xyz).query(P - bias, k=K)
        vf_h = np.nanmean(vf[nb], axis=1); vb_h = np.nanmean(vbk[nb], axis=1)
        dn = cKDTree(cands[f + 1]['P']).query(P + vf_h, distance_upper_bound=tol)[0]
        dp = cKDTree(cands[f - 1]['P']).query(P + vb_h, distance_upper_bound=tol)[0]
        out[f] = np.where(np.isfinite(dn) & np.isfinite(dp), dn + dp, np.inf)
    return out
fs = flow_scores(0.1)
med = [np.nanmedian(np.concatenate([cands[f]['mass'][:, c] for f in inner])) for c in range(C)]
def mass_ok(d, width):
    lm = np.log(d['mass'] / np.array(med)[None, :])            # brightness relative to the camera's typical leftover
    lm_max = np.nanmax(lm, axis=1); lm_min = np.nanmin(lm, axis=1)
    return (lm_max - lm_min) <= width
print("\n--- D: exclusivity and brightness (resolvable leftovers, flow +-0.1 mm) ---")
base = {f: np.isfinite(fs[f]) & cands[f]['single'] for f in inner}
report("flow-confirmed, resolvable (no exclusivity)", base)
for w in (1.0, 0.6, 0.3):
    report(f"  + brightness consistent between views (+-{w} in ln)", {f: base[f] & mass_ok(cands[f], w) for f in inner})
def exclusive(sel, order_key):
    out = {}
    for f in inner:
        d = cands[f]; idx = np.flatnonzero(sel[f]); used = set(); keep = np.zeros(len(d['ncam']), bool)
        for m in idx[np.argsort(order_key(d, idx), kind="stable")]:
            cams = [(c, int(d['ids'][m, c])) for c in range(C) if d['ids'][m, c] >= 0]
            if any(t in used for t in cams):
                continue
            keep[m] = True; used.update(cams)
        out[f] = keep
    return out
def key(d, idx):
    return np.where(d['ncam'][idx] >= 3, 0.0, 1.0) * 10 + fs[d['f']][idx]
report("  + exclusivity (3-view first, then best flow fit)", exclusive(base, key))
report("  + exclusivity + brightness (+-0.6)", exclusive({f: base[f] & mass_ok(cands[f], 0.6) for f in inner}, key))
base3 = {f: (np.isfinite(fs[f]) | (cands[f]['ncam'] >= 3)) & cands[f]['single'] for f in inner}
def key3(d, idx):
    return np.where(d['ncam'][idx] >= 3, 0.0, 10.0) + np.where(np.isfinite(fs[d['f']][idx]), fs[d['f']][idx], 1.0)
report("births + flow pairs, resolvable, exclusive", exclusive(base3, key3))
report("births + flow pairs, resolvable, exclusive + brightness", exclusive({f: base3[f] & (mass_ok(cands[f], 0.6) | (cands[f]['ncam'] >= 3)) for f in inner}, key3))

# ---- E: no oracle knowledge of "single occupant": guess it from the leftover's brightness ----------------------
print(f"\n--- E: noise on known neighbours {NOISE_K} px; single/merged guessed from brightness ---")
singles_mass = [np.concatenate([cands[f]['mass'][cands[f]['single'] & (cands[f]['ids'][:, c] >= 0), c] for f in inner]) for c in range(C)]
med_single = [np.median(m) for m in singles_mass]
for thr in (1.4, 1.8):
    est = {}
    for f in inner:
        d = cands[f]; ok = np.ones(len(d['ncam']), bool)
        for c in range(C):
            used = d['ids'][:, c] >= 0
            ok &= ~used | (np.nan_to_num(d['mass'][:, c]) / med_single[c] <= thr)
        est[f] = ok
    # how good is the guess?
    tp = sum(int(np.sum(est[f] & cands[f]['single'])) for f in inner); fp = sum(int(np.sum(est[f] & ~cands[f]['single'])) for f in inner)
    print(f"brightness guess (leftover mass <= {thr} x typical single): of the hypotheses accepted, {fp / max(tp + fp, 1):.1%} are really merged leftovers")
    b3 = {f: (np.isfinite(fs[f]) | (cands[f]['ncam'] >= 3)) & est[f] for f in inner}
    report(f"  births + flow pairs, exclusive + brightness (guessed singles, thr {thr})", exclusive({f: b3[f] & (mass_ok(cands[f], 0.6) | (cands[f]['ncam'] >= 3)) for f in inner}, key3))
b3 = {f: (np.isfinite(fs[f]) | (cands[f]['ncam'] >= 3)) & cands[f]['single'] for f in inner}
report("  (oracle singles, for comparison)", exclusive({f: b3[f] & (mass_ok(cands[f], 0.6) | (cands[f]['ncam'] >= 3)) for f in inner}, key3))

print("\n--- F: the bottom line, no oracle: today's births alone vs today's births + new filtered pairs ---")
est = {}
for f in inner:
    d = cands[f]; ok = np.ones(len(d['ncam']), bool)
    for c in range(C):
        used = d['ids'][:, c] >= 0
        ok &= ~used | (np.nan_to_num(d['mass'][:, c]) / med_single[c] <= 1.8)
    est[f] = ok
new_pairs = exclusive({f: (cands[f]['ncam'] == 2) & np.isfinite(fs[f]) & est[f] & mass_ok(cands[f], 0.6) for f in inner}, key3)
births = {f: cands[f]['ncam'] >= 3 for f in inner}
b_found = report("today's births (>=3 views, one frame)", births)
u_found = report("today's births + new pairs (flow, exclusive, brightness)", {f: births[f] | new_pairs[f] for f in inner})
npf = sum(int(new_pairs[f].sum()) for f in inner) / len(inner)
print(f"   -> {(u_found - b_found) / n_missed:+.1%} of the missed particles recovered; extra hypotheses kept per frame: {npf:.0f}")

print("\n--- G: multiplicity decided at the hypothesis level (no blob-level guess) ---")
allok = {f: np.ones(len(cands[f]['ncam']), bool) for f in inner}
for w in (0.6, 0.4, 0.25):
    np_ = exclusive({f: (cands[f]['ncam'] == 2) & np.isfinite(fs[f]) & mass_ok(cands[f], w) for f in inner}, key3)
    u_found = report(f"births + pairs(flow, exclusive, brightness +-{w}), NO single guess", {f: births[f] | np_[f] for f in inner})
    print(f"   -> {(u_found - b_found) / n_missed:+.1%} of the missed particles recovered; extra hypotheses kept per frame: {sum(int(np_[f].sum()) for f in inner) / len(inner):.0f}")

print("\n--- H: what a single/merged decision is worth for today's births (>=3 views, one frame) ---")
def view_features(d):
    lm = np.log(np.nan_to_num(d['mass'], nan=1.0) / np.array(med_single)[None, :])
    return lm, np.log1p(np.nan_to_num(d['d20'])), np.log1p(np.nan_to_num(d['d40']))
# per-view training set: (camera, leftover target) of the hypotheses, label = single occupant
def view_table(fs_):
    Xs, ys = [], []
    for f in fs_:
        d = cands[f]; lm, a, b = view_features(d)
        for c in range(C):
            u = d['ids'][:, c] >= 0
            sing = np.array([len(t) == 1 for t in d['orig'][c]])[d['ids'][u, c]]
            Xs.append(np.column_stack([lm[u, c], lm[u, c] ** 2, a[u, c], b[u, c]])); ys.append(sing.astype(float))
    return np.vstack(Xs), np.concatenate(ys)
from scipy.optimize import minimize as _min


def fit_logit(Xs, ys):
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-9; A = np.column_stack([np.ones(len(Xs)), (Xs - mu) / sd])
    w = _min(lambda w: np.sum(np.logaddexp(0, A @ w) - ys * (A @ w)) + 5e-4 * np.sum(w[1:] ** 2), np.zeros(A.shape[1]), method="L-BFGS-B").x
    return lambda X_: 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X_)), (X_ - mu) / sd]) @ w)))
even = [f for f in inner if f % 2 == 0]; odd = [f for f in inner if f % 2 == 1]
models = {0: fit_logit(*view_table(odd)), 1: fit_logit(*view_table(even))}      # apply to the other parity
def p_single(d, f):
    lm, a, b = view_features(d); pr = np.ones(len(d['ncam']))
    mdl = models[f % 2]
    for c in range(C):
        u = d['ids'][:, c] >= 0
        pv = mdl(np.column_stack([lm[u, c], lm[u, c] ** 2, a[u, c], b[u, c]]))
        pr[u] *= pv
    return pr
births = {f: cands[f]['ncam'] >= 3 for f in inner}
report("today's births, unfiltered", births)
for tau in (0.3, 0.5, 0.7):
    report(f"  filtered by a learned single/merged model (P(all views single) > {tau})", {f: births[f] & (p_single(cands[f], f) > tau) for f in inner})
report("  + views must agree in brightness (+-0.6)", {f: births[f] & mass_ok(cands[f], 0.6) for f in inner})
report("  + both: model (0.5) and brightness agreement", {f: births[f] & (p_single(cands[f], f) > 0.5) & mass_ok(cands[f], 0.6) for f in inner})
report("  oracle: all views single occupant", {f: births[f] & cands[f]['single'] for f in inner})
