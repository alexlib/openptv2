"""Audit real jet links and extrapolate into adjacent unused frames."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.recorrespond import load_parameters

from .fast_pipeline import frames as capture
from .jet_check import chains, lpt
from .metrics import _match
from .motion_stereo import project
from .stream_overlap import frames, groups, overlap
from .stream_peaks import points
from .stream_stereo import exclusive


def votes(px, targets):
    out = np.zeros(px.shape[:2], bool)
    for c, uv in enumerate(targets):
        i, _ = exclusive(px[:, c], uv, 1.5).T
        out[i, c] = True
    return out


def edges(gs):
    ends = np.cumsum([len(g) for g in gs]) - 1
    mask = np.ones(ends[-1] + 1, bool)
    mask[ends] = False
    return np.flatnonzero(mask)


def extrapolate(g):
    """Input ordered from window boundary toward interior."""
    return g[0, 2:] + 0.5 * (g[0, 2:] - g[2, 2:])


def bright(px, images):
    """3x3 maximum minus median on a square ring, in original pixel levels."""
    dy, dx = np.mgrid[-4:5, -4:5]
    r = np.maximum(abs(dx), abs(dy))
    result = np.zeros(len(px), int)
    for c, image in enumerate(images):
        x, y = np.floor(px[:, c]).astype(int).T
        h, w = image.shape
        ok = (x >= 4) & (y >= 4) & (x < w - 4) & (y < h - 4)
        patch = image[y[ok, None] + dy.ravel(), x[ok, None] + dx.ravel()]
        result[ok] += (
            patch[:, r.ravel() <= 1].max(1)
            - np.median(patch[:, r.ravel() == 4], axis=1)
            >= 15
        )
    return result >= 3


def raw_check(gs, ref, images, cs, cp):
    rows = []
    for t, step in [(52, 1), (98, -1)]:
        oriented = [g[::step] for g in gs if g[::step][0, 1] == t + step]
        if not oriented:
            continue
        xyz = np.array([g[0, 2:] for g in oriented])
        delta = np.array([extrapolate(g) for g in oriented]) - xyz
        other = ref[t + step - 53][:, 2:]
        far = cKDTree(other).query(xyz)[0] > 0.1
        pred = project(xyz + delta, cs, cp)
        fixed = project(xyz, cs, cp)
        reverse = project(xyz - delta, cs, cp)
        rows.append(
            np.column_stack(
                [
                    far,
                    *[
                        bright(p, images[t])
                        for p in (pred, fixed, reverse, pred + [8, 0])
                    ],
                ]
            )
        )
    out = {}
    data = np.vstack(rows) if rows else np.empty((0, 5), bool)
    for label, subset in [("all", data), ("far", data[data[:, 0]])]:
        out[label + "_n"] = len(subset)
        for k, n in zip(("motion", "static", "reverse", "shift"), subset[:, 1:].T):
            out[label + "_" + k] = int(n.sum())
    return out


def score(gs, uv, cs, cp):
    ix = edges(gs)
    a = np.vstack(gs)
    out = dict(
        links=len(ix),
        segments=len(gs),
        long_links=sum(len(g) - 1 for g in gs if len(g) >= 20),
        small_extent=sum(
            len(g) - 1 for g in gs if np.linalg.norm(np.ptp(g[:, 2:], axis=0)) < 0.1
        ),
    )
    hit = np.zeros((2, len(a), 4), bool)
    for t in range(53, 98):
        rows = np.flatnonzero(a[:, 1] == t)
        if not len(rows):
            continue
        px = project(a[rows, 2:], cs, cp)
        for k in range(2):
            hit[k, rows] = votes(px + [8 * k, 0], uv[t])
    for key, h in zip(("same", "shift"), hit):
        n = (h[ix] & h[ix + 1]).sum(1)
        for m in (2, 3):
            out[key + str(m)] = int((n >= m).sum())
    ends = []
    for t, step in [(52, 1), (98, -1)]:
        oriented = [g[::step] for g in gs if g[::step][0, 1] == t + step]
        if not oriented:
            continue
        pred = project(np.array([extrapolate(g) for g in oriented]), cs, cp)
        fixed = project(np.array([g[0, 2:] for g in oriented]), cs, cp)
        ends.append(
            np.column_stack(
                [votes(p, uv[t]).sum(1) for p in (pred, fixed, pred + [8, 0])]
            )
        )
    values = np.vstack(ends) if ends else np.empty((0, 3))
    out["ends"] = len(values)
    for key, n in zip(("predict", "fixed", "offset"), values.T):
        for m in (2, 3):
            out[key + str(m)] = int((n >= m).sum())
    return out


def shared_lengths(gs, ref, cohort=None):
    """Count common links by whether each containing segment spans >=20 frames."""
    counts = np.zeros((2, 2), int)
    prev = {}
    for t, (a, b) in enumerate(zip(frames(gs), frames(ref))):
        idx = _match(a[:, 2:], b[:, 2:], 0.1)
        now = {int(i): int(j) for i, j in zip(a[idx >= 0, 0], b[idx[idx >= 0], 0])}
        for i, j in now.items():
            if prev.get(i) == j:
                if cohort is not None:
                    cohort[t, j] = len(gs[i]) >= 20
                counts[int(len(gs[i]) >= 20), int(len(ref[j]) >= 20)] += 1
        prev = now
    return dict(
        zip(
            ("short_both", "long_ref_only", "long_method_only", "long_both"),
            counts.ravel(),
        )
    )


def run(root):
    old = root.parent / "fast25"
    rows = []
    for s in (6, 7):
        src = root.parent / "jet_cal" / ("conventional" if s == 6 else "sequence7")
        cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
        uv = {
            t: [points(rec, True) for rec in data]
            for t, data in enumerate(capture(src, root, 52, 47, False), 52)
        }
        images = {}
        for t in (52, 98):
            images[t] = []
            for c in range(4):
                with Image.open(src / f"img/cam{c}/{t:08d}.tif") as im:
                    images[t].append(np.array(im))
        methods = {}
        for floor, path in [(130, old), (90, root)]:
            a = lpt(path / f"lpt{s}", 44)
            a[:, 1] += 52
            methods[f"lpt{floor}"] = chains(a)
        refs = {key: frames(gs) for key, gs in methods.items()}
        methods["v2"] = groups(old / f"wall{s}_baseline.zarr", 53, 45)
        methods["v355"] = chains(np.load(old / f"tracks_{s}_53_-1.npy"))
        for floor in (90, 130):
            methods[f"v3{floor}"] = chains(
                np.load(root / f"tracks_{s}_53_-1_{floor}.npy")
            )
        cohorts = {}
        for key, gs in methods.items():
            row = dict(seq=s, method=key, **score(gs, uv, cs, cp))
            for label, ref in refs.items():
                row["common_" + label] = overlap(gs, ref, 0.1)
            other = frames(methods["v355"]) if key.startswith("lpt") else refs["lpt90"]
            shared = shared_lengths(gs, methods["lpt90"], cohorts.setdefault(key, {}))
            assert sum(shared.values()) == row["common_lpt90"]
            row.update(shared)
            row.update(raw_check(gs, other, images, cs, cp))
            rows.append(row)
        common = cohorts["v355"].keys() & cohorts["v390"].keys()
        for key in ("v355", "v390", "lpt90"):
            print(s, key, len(common), sum(cohorts[key][k] for k in common))
    table = pd.DataFrame(rows)
    table.to_csv(root / "audit.csv", index=False)
    print(table.drop(columns="seq").groupby("method").sum().to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
