"""Synchronous extension from both ends using free targets, with optional 2D motion."""

import numpy as np
from scipy.spatial import cKDTree

from .directional import confirm, directional_gate
from .motion_stereo import project
from .skip_track import intersect


def fronts(links, n):
    nxt = {(t, i): (u, j) for t, i, u, j in links}
    prev = {v: k for k, v in nxt.items()}
    for step, inside, outside in [(1, prev, nxt), (-1, nxt, prev)]:
        for t, i in inside.keys() - outside.keys():
            if not 0 <= t + step < n:
                continue
            p = inside[t, i]
            if p in inside:
                yield (t + step, step, i, p[1], inside[p][1])


def extend(
    x,
    links,
    uv,
    owners,
    cs,
    cp,
    radius,
    views=2,
    rounds=2,
    motion=True,
    gate=1.0,
    tol=0.05,
    rescue_px=None,
    direction=None,
):
    """Only append new points. Each input link joins adjacent frames."""
    pos = list(x)
    own = list(owners)
    out = list(links)
    added = []
    for turn in range(rounds):
        todo = sorted(fronts(out, len(pos)))
        if not todo:
            break
        t, s, i, _, k = np.array(todo).T
        current = np.array([pos[u - d][a] for u, d, a, _, _ in todo])
        past = np.array([pos[u - 3 * d][c] for u, d, _, _, c in todo])
        pred = current + 0.5 * (current - past)
        px = project(pred, cs, cp)
        ids = np.full(px.shape[:2], -1, int)
        for u in np.unique(t):
            rows = np.flatnonzero(t == u)
            for c, data in enumerate(uv[u]):
                free = np.ones(len(data), bool)
                claims = own[u][:, c]
                free[claims[claims >= 0]] = False
                ix = np.flatnonzero(free)
                if not len(ix):
                    continue
                guess = px[rows, c].copy()
                if motion:
                    for d in (-1, 1):
                        m = np.flatnonzero(s[rows] == d)
                        if not len(m):
                            continue
                        r = rows[m]
                        a = own[u - d][i[r], c]
                        b = own[u - 3 * d][k[r], c]
                        ok = (a >= 0) & (b >= 0)
                        estimate = (
                            1.5 * uv[u - d][c][a[ok]] - 0.5 * uv[u - 3 * d][c][b[ok]]
                        )
                        delta = estimate - guess[m[ok]]
                        guess[m[ok]] += 0.5 * np.clip(delta, -gate, gate)
                distance, hit = cKDTree(data[ix]).query(
                    guess, distance_upper_bound=gate
                )
                ok = np.isfinite(distance)
                count = np.bincount(hit[ok], minlength=len(ix) + 1)
                take = ok & (count[hit] == 1)
                ids[rows[take], c] = ix[hit[take]]
        for u in np.unique(t):
            rows = np.flatnonzero((t == u) & ((ids >= 0).sum(1) >= views))
            if not len(rows):
                continue
            fit = intersect(ids[rows], uv[u], cs, cp)
            error = np.linalg.norm(fit - pred[rows], axis=1)
            keep = error < radius * tol
            if direction:
                check = np.flatnonzero(~keep & (error < 2 * radius * tol))
                if len(check) and direction in ("next2", "next3"):
                    rr = rows[check]
                    keep[check] = confirm(
                        fit[check],
                        current[rr],
                        s[rr],
                        u,
                        uv,
                        cs,
                        cp,
                        int(direction[-1]),
                    )
                elif len(check):
                    keep[check] = directional_gate(
                        fit[check],
                        pred[rows[check]],
                        ids[rows[check]],
                        cs,
                        cp,
                        radius * tol,
                        direction,
                    )
            if rescue_px is not None:
                # Only relax predictions with independent geometric support.
                check = np.flatnonzero(
                    ~keep & (error < 2 * radius * tol) & ((ids[rows] >= 0).sum(1) >= 3)
                )
                if len(check):
                    reprojected = project(fit[check], cs, cp)
                    agree = np.ones(len(check), bool)
                    for c, data in enumerate(uv[u]):
                        idx = ids[rows[check], c]
                        seen = idx >= 0
                        agree[seen] &= (
                            np.linalg.norm(
                                reprojected[seen, c] - data[idx[seen]], axis=1
                            )
                            < rescue_px
                        )
                    keep[check] = agree
            keep &= np.linalg.norm(fit - current[rows], axis=1) < radius / 2
            # Protect existing reconstructions. Reject near-coincident new points.
            if len(pos[u]):
                keep &= cKDTree(pos[u]).query(fit)[0] > radius * 0.05
            if len(fit) > 1:
                keep &= cKDTree(fit).query(fit, k=2)[0][:, 1] > radius * 0.05
            rows = rows[keep]
            if not len(rows):
                continue
            for h, r in enumerate(rows, len(pos[u])):
                a = (u - s[r], i[r])
                b = (u, h)
                out.append((*a, *b) if s[r] > 0 else (*b, *a))
                added.append((u, h, turn))
            pos[u] = np.vstack((pos[u], fit[keep]))
            own[u] = np.vstack((own[u], ids[rows]))
    return pos, out, own, added
