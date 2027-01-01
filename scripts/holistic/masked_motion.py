"""Remove four frames of 3D measurements and replay from either direction."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .comparison import MANIFEST, _world
from .link_ledger import BLOCKS, stage10
from .metrics import _match
from .skip_track import intersect
from .tracklet_extension import extend

GATES = {"tight": 0.025, "normal": 0.05, "wide": 0.10}


def mask(x, links, uv, own, cs, cp, r, tol, rescue_px=None, direction=None):
    seeds = [e for e in links if e[0] < 2]
    y, out, _, _ = extend(
        x[:3] + [v[:0] for v in x[3:]],
        seeds,
        uv,
        own[:3] + [v[:0] for v in own[3:]],
        cs,
        cp,
        r,
        rounds=4,
        tol=tol,
        rescue_px=rescue_px,
        direction=direction,
    )
    return y, out


def oracle(df, uv, cs, cp):
    ids = np.full((len(df), len(cs)), -1, int)
    for c, data in enumerate(uv):
        prefix = f"cam{c + 1}_"
        ok = df[prefix + "rendered"].values == 1
        ids[ok, c] = _match(
            df.loc[ok, [prefix + "u", prefix + "v"]].values + 0.5, data, 1.5
        )
    use = (ids >= 0).sum(1) >= 2
    fit = np.full((len(df), 3), np.nan)
    fit[use] = intersect(ids[use], uv, cs, cp)
    return fit


def paths(y, out, p):
    # Require a continuous path from the original seed with one matched identity.
    result = np.full(p.shape, np.nan)
    valid = np.zeros(len(y[0]), bool)
    prev = np.empty(0, dtype=int)
    for t, v in enumerate(y):
        lab = _match(v, p[t], 0.03)
        if t == 0:
            valid = lab >= 0
        else:
            keep = np.zeros(len(v), bool)
            for a, i, b, j in out:
                if b == t:
                    keep[j] = valid[i] and prev[i] == lab[j]
            valid = keep
        result[t, lab[valid]] = v[valid]
        prev = lab
    return result


def compare(first, direction, p, orig, ref, tests):
    for t in range(3, 7):
        sl = slice(t - 2, t + 1)
        true = np.diff(p[sl], n=2, axis=0)[0]
        energy = (true**2).sum(1)
        high = energy >= np.quantile(energy, 0.9)
        eligible = np.isfinite(orig[6, :, 0])
        common = eligible.copy()
        for v in tests.values():
            common &= np.isfinite(v[t, :, 0])
        for name, v in tests.items():
            ok = eligible & np.isfinite(v[t, :, 0])
            for sample, m in [("accepted", ok), ("paired", common)]:
                m = m & np.isfinite(ref[sl]).all((0, 2))
                row = dict(
                    first=first,
                    direction=direction,
                    depth=t - 2,
                    gate=name,
                    sample=sample,
                    eligible=eligible.sum(),
                    tail=(eligible & high).sum(),
                    accepted=ok.sum(),
                    high=(ok & high).sum(),
                    n=m.sum(),
                    energy=energy[m].sum(),
                )
                for key, arr in [("original", orig), ("oracle", ref), ("replay", v)]:
                    a = np.diff(arr[sl, m], n=2, axis=0)[0]
                    row[key] = (a * true[m]).sum()
                    row[key + "_sq"] = ((a - true[m]) ** 2).sum()
                yield row


def run(root, frames, first, folder, geometry=False):
    x, links, uv, own, cs, cp, r, *_ = stage10(root, 0, first, folder)
    for d in [1, -1]:
        l = links if d == 1 else [(12 - u, j, 12 - t, i) for t, i, u, j in links]
        l = [e for e in l if e[2] < 7]
        a, b, c = [v[::d][:7] for v in (x, uv, own)]
        dfs = [frames[first + t] for t in list(range(13))[::d][:7]]
        assert all(np.array_equal(df.track_id, dfs[0].track_id) for df in dfs)
        p = np.array([_world(df[["x", "y", "z"]].values) for df in dfs])
        orig = paths(a, l, p)
        ref = np.array(
            [oracle(df, data, cs, cp) for df, data in zip(dfs, b, strict=True)]
        )
        if geometry:
            tests = {
                name: paths(*mask(a, l, b, c, cs, cp, r, tol, direction=mode), p)
                for name, tol, mode in [
                    ("normal", 0.05, None),
                    ("iso65", 0.065, None),
                    ("covariance", 0.05, "covariance"),
                ]
            }
        else:
            tests = {
                name: paths(*mask(a, l, b, c, cs, cp, r, tol), p)
                for name, tol in GATES.items()
            }
            tests["rescue"] = paths(*mask(a, l, b, c, cs, cp, r, 0.05, 0.35), p)
        yield from compare(first, d, p, orig, ref, tests)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    frames = {
        k: g.sort_values("track_id")
        for k, g in pd.read_csv(MANIFEST).groupby("runtime_frame_0based")
    }
    rows = []
    for first, folder in BLOCKS.items():
        rows.extend(run(root, frames, first, folder, "geometry" in sys.argv[2:]))
        pd.DataFrame(rows).to_csv(root / "masked.csv", index=False)
        print(first, flush=True)
