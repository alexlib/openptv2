"""Where does the velocity error of a tracker come from? (docs/plans/archive/2026-11-29-hidden-partners-pairs-over-time.md, section 7)

    uv run python scripts/study_hidden_partners/headroom_repair.py CASE TRACKER [TRACKER ...]   (runs in SYNTH_BENCH_WORK)

  Repair its tracks with truth, step by step:
  V1: cut every wrong link (a link is right if both ends are the same true particle)
  V2: + remove ghost points (points that are no particle) from the tracks
  oracle: perfect linking of the input points.
Scored as the benchmark does (common set with plain two_phase)."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # synth_bench
import synth_bench as sb  # noqa: E402

case = sys.argv[1]; trackers = sys.argv[2:]
cd = sb.WORK / "cases" / case
tr = np.load(cd / "truth.npz")
by_frame = {}
for f in np.unique(tr["frame"]):
    m = tr["frame"] == f
    by_frame[int(f)] = (tr["pos_mm"][m], tr["particle_id"][m], cKDTree(tr["pos_mm"][m]))
flow = sb.Flow()
ref_pred = dict(np.load(sb.WORK / "runs" / case / "two_phase" / "pred.npz"))
ref = sb.evaluate_pred(cd, ref_pred, flow)
ref_keys = ref["_keys"]
def score(pred):
    r = sb.evaluate_pred(cd, pred, flow, ref_keys=ref_keys)
    return r["vel_err_common"], r["vel_err_rel"], r["yield"], r["raw_link_precision"]
for t in trackers:
    pred = dict(np.load(sb.WORK / "runs" / case / t / "pred.npz"))
    frame, pos, trajid = pred["frame"], pred["pos"], pred["trajid"]
    g0, _, off = sb._match(by_frame, frame, pos, 0.6)
    bias = np.median(off[g0 >= 0], axis=0)
    gid, _, _ = sb._match(by_frame, frame, pos - bias, 0.4)
    o = np.lexsort((frame, trajid)); fo, to, go, po = frame[o], trajid[o], gid[o], pos[o]
    same = (to[1:] == to[:-1]) & (go[1:] >= 0) & (go[1:] == go[:-1])
    link = to[1:] == to[:-1]
    n_links = int(link.sum()); n_wrong = int((link & ~same).sum())
    base = score(pred)
    # V1: cut wrong links
    brk = np.r_[True, ~same]
    v1 = {"trajid": np.cumsum(brk), "frame": fo, "pos": po}
    s1 = score(v1)
    # V2: also drop ghost points
    keep = go >= 0
    brk2 = np.r_[True, ~same][keep]
    v2 = {"trajid": np.cumsum(brk2), "frame": fo[keep], "pos": po[keep]}
    s2 = score(v2)
    # V3: also join the pieces of every particle (identity tracks of the kept points, gaps up to 3 frames bridged)
    gk, fk, pk = go[keep], fo[keep], po[keep]
    o3 = np.lexsort((fk, gk)); g3, f3, p3 = gk[o3], fk[o3], pk[o3]
    brk3 = np.r_[True, (g3[1:] != g3[:-1]) | (np.diff(f3) > 4)]
    v3 = {"trajid": np.cumsum(brk3), "frame": f3, "pos": p3}
    s3 = score(v3)
    print(f"{t:44s}   V3 + pieces joined (perfect recall of the kept points) {s3[0]:.4f} ({s3[0] / base[0] - 1:+.1%})")
    print(f"{t:44s} links {n_links}, wrong {n_wrong / n_links:5.1%} | vErrC: as is {base[0]:.4f}  wrong links cut {s1[0]:.4f} ({s1[0] / base[0] - 1:+.1%})  + ghost points removed {s2[0]:.4f} ({s2[0] / base[0] - 1:+.1%})", flush=True)
