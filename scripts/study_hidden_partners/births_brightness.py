"""The real births step (merge_post.birth_targets + birth_points) on a benchmark case, with and without a
brightness-agreement check between the views of each birth.  Truth-scored as joint_birth_quality.py.

    uv run python scripts/study_hidden_partners/births_brightness.py CASE [N_FRAMES]
(births_brightness_width in merge_post.birth_points; plan section 6)"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # synth_bench, joint_bounds
sys.path.insert(0, str(HERE))
import joint_bounds as jb
import synth_bench as sb
from scipy.spatial import cKDTree

from openptv2.merge_post import (
    arrays_from_store,
    birth_points,
    birth_targets,
    estimate_signatures,
    extend_membership,
)
from openptv2.merge_refine import refine_merged
from openptv2.storage import RunStore

case = sys.argv[1]; max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 60
case_dir, info, exp, _s, tr = jb.case_setup(case, require_blob=False)
cpar, cals, vpar = exp.cpar, list(exp.cals), exp.vpar
C, n_out = len(cals), min(info["n_out"], max_frames)
os.environ["KEEP_STORE"] = "1"
run_dir = sb.WORK / "runs" / case / "two_phase"
if not (run_dir / "res" / "run.zarr").exists():
    sb.track(case, "two_phase")
st = RunStore(run_dir / "res" / "run.zarr", mode="r")
a = arrays_from_store(st, "ptv_is", 1, n_out, C)
blob, centre, sumg, _n = extend_membership(a["frame"], a["pos"], a["blob"], a["centre"], a["sumg"], a["blobs"], cpar, cals, radius=2.0)
sig = estimate_signatures(a["tid"], a["frame"], blob, sumg)
res = refine_merged(a["frame"], a["tid"], blob, centre, sumg, cpar, cals, vpar, signatures=sig, partner_min_len=10)
counts = {(f, c): np.asarray(st.root[f"targets/cam_{c}/frame_{f:06d}"])[:, 3:6].astype(int) for f in range(1, n_out + 1) for c in range(C)}
from openptv2.loco import project_pixels

fallback = np.full(res.pred_px.shape, np.nan); okx = np.isfinite(res.x[:, 0])
for c in range(C):
    m = okx & (blob[:, c] >= 0); fallback[m, c] = project_pixels(res.x[m], cals[c], cpar)
targets = birth_targets(a["frame"], blob, res.pred_px, sig, a["blobs"], counts, min_resid=0.25, fallback_px=fallback)
births = birth_points(targets, range(1, n_out + 1), cpar, cals, vpar, need_residual=True, min_cams=3)
bp, bf, bb = births["pos"], births["frame"], births["blob"]
print(f"{case}: {n_out} frames; old cloud {len(a['pos'])} points; births {len(bp)} ({len(bp) / n_out:.0f}/frame)")

# per-view mass of every birth: the virtual target it used (src blob -> target mass)
mass = np.full(bb.shape, np.nan)
lookup = {}
for (f, c), t in targets.items():
    for k in range(len(t["src"])):
        lookup[(int(f), c, int(t["src"][k]))] = float(t["sumg"][k])
for i in range(len(bp)):
    for c in range(C):
        if bb[i, c] >= 0:
            mass[i, c] = lookup.get((int(bf[i]), c, int(bb[i, c])), np.nan)
med = [np.nanmedian(mass[:, c]) for c in range(C)]
lm = np.log(np.maximum(mass, 1) / np.array(med)[None, :])
spread = np.nanmax(lm, axis=1) - np.nanmin(lm, axis=1)

# truth scoring
fr_t, pos_t = tr["frame"], tr["pos_mm"]
d0 = []
for f in range(1, n_out + 1, 5):
    t = pos_t[fr_t == f]; p0 = a["pos"][a["frame"] == f]
    d, j = cKDTree(t).query(p0); d0.append((p0 - t[j])[d < 0.6])
bias = np.median(np.vstack(d0), axis=0)
near = np.zeros(len(bp), bool); new = np.zeros(len(bp), bool); tid = np.full(len(bp), -1)
n_missing = 0
for f in range(1, n_out + 1):
    r = np.flatnonzero(bf == f); t_idx = np.flatnonzero(fr_t == f)
    p0 = a["pos"][a["frame"] == f] - bias
    d_old, _ = cKDTree(p0).query(pos_t[t_idx]); n_missing += int(np.sum(d_old > 0.4))
    if not len(r): continue
    d, j = cKDTree(pos_t[t_idx]).query(bp[r] - bias)
    near[r] = d < 0.4
    d2, _ = cKDTree(p0).query(pos_t[t_idx][j]); new[r] = near[r] & (d2 > 0.4); tid[r] = np.where(new[r], t_idx[j], -1)
def show(label, keep):
    k = int(keep.sum()); n_new = int((keep & new).sum()); uniq = len(np.unique(tid[keep & new]))
    print(f"  {label:44s} births {k:6d}  wrong (not near any particle) {1 - near[keep].mean():5.1%}  new real particles {uniq / n_missing:5.1%} of those missing from the old cloud  ({uniq / n_out:.0f}/frame, wrong {int((~near[keep]).sum()) / n_out:.0f}/frame)")
show("births as they are (main today)", np.ones(len(bp), bool))
for w in (1.2, 0.9, 0.6, 0.4):
    show(f"+ views agree in brightness (+-{w} ln)", spread <= w)
