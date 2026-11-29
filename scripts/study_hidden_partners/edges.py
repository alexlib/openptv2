"""All epipolar-consistent pairs of targets (every edge of the matcher's candidate table)."""
import numpy as np


def pool_edges(rows, cpar, cals, vpar, min_q=None):
    from openptv2.algorithms import correspondences as ac
    from openptv2.algorithms.tracking_frame_buf import Frame, Target
    n_cams = len(rows)
    frm = Frame(num_cams=n_cams, max_targets=max(1, max(len(r) for r in rows)))
    for c, r in enumerate(rows):
        frm.targets[c] = [Target(pnr=i, x=float(t[1]), y=float(t[2]), n=int(t[3]), nx=int(t[4]), ny=int(t[5]),
                                 sumg=int(t[6]), tnr=-1) for i, t in enumerate(r)]
        frm.num_targets[c] = len(r)
    corrected = ac.correct_frame(frm, cals, cpar, 1e-5)
    p1, n, p2, corr, dist = ac.allocate_adjacency_arrays(n_cams, frm.num_targets)
    ac.match_pairs(p1, n, p2, corr, dist, corrected, frm, vpar, cpar, cals)
    pnr = [np.array([c.pnr for c in corrected[cam]], np.int32) for cam in range(n_cams)]
    min_q = vpar.corrmin if min_q is None else min_q
    ca, cb, ia, ib, qq = [], [], [], [], []
    sat = 0
    for i1 in range(n_cams - 1):
        for i2 in range(i1 + 1, n_cams):
            tc = len(rows[i1])
            nn = np.asarray(n[i1, i2, :tc])
            sat += int((nn >= ac.MAXCAND).sum())
            for k in range(int(nn.max()) if tc else 0):
                ii = np.flatnonzero(nn > k)
                s2 = np.asarray(p2[i1, i2, ii, k]); q = np.asarray(corr[i1, i2, ii, k]) / np.maximum(np.asarray(dist[i1, i2, ii, k]), 1e-12)
                ok = q > min_q
                ii, s2, q = ii[ok], s2[ok], q[ok]
                ca.append(np.full(len(ii), i1)); cb.append(np.full(len(ii), i2))
                ia.append(pnr[i1][np.asarray(p1[i1, i2, ii])]); ib.append(pnr[i2][s2]); qq.append(q)
    def cat(l, dt):
        return np.concatenate(l).astype(dt) if l else np.zeros(0, dt)
    return cat(ca, int), cat(cb, int), cat(ia, int), cat(ib, int), cat(qq, float), sat, int(vpar.corrmin)
