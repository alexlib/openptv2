"""Evaluate proposals on frozen Synthetic-CompleteTest links. Never edit the store."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from openptv2.tracking_postprocess import relink_trajectory_gaps

from . import appearance, reference
from .predict import ranked as rank_joins


class MemoryStore:
    """Minimal in-memory RunStore interface for the unmodified gap relinker."""

    def __init__(self, xyz, edges):
        self.rows = {
            f: (np.full(len(x), -1), np.full(len(x), -2), x) for f, x in xyz.items()
        }
        for f, i, g, j in edges:
            if g != f + 1:
                raise ValueError("Expected an adjacent-only reference")
            self.rows[f][1][i] = j
            self.rows[g][0][j] = i

    def has_linkage(self, f, name):
        return f in self.rows

    def read_linkage(self, f, name):
        return self.rows[f]

    def write_linkage_many(self, frames, links, positions, name):
        for f, (prev, nxt), pos in zip(frames, links, positions):
            self.rows[f] = prev, nxt, pos


def stock(xyz, edges, accel, strict):
    store = MemoryStore(xyz, edges)
    ends = {f: nxt < 0 for f, (_, nxt, _) in store.rows.items()}
    starts = {f: prev < 0 for f, (prev, _, _) in store.rows.items()}
    stats = relink_trajectory_gaps(
        "ptv_is",
        min(xyz),
        max(xyz),
        store=store,
        max_gap=2,
        max_accel_err=accel,
        require_bidir_vel=strict,
        uniqueness_ratio=1.5 if strict else 0,
    )
    added = []
    for f, (_, nxt, _) in sorted(store.rows.items()):
        for i in np.flatnonzero(ends[f] & (nxt >= 0)):
            j = nxt[i]
            # The reference assigns shorter steps first. Consume each target once.
            for g in [f + 2, f + 3]:
                if (
                    g in starts
                    and j < len(starts[g])
                    and starts[g][j]
                    and store.rows[g][0][j] == i
                ):
                    added.append((f, int(i), g, int(j)))
                    starts[g][j] = False
                    break
    assert len(added) == stats["bridged_gaps"]
    return added


def labels(xyz, truth, tolerance):
    """One-to-one conservative endpoint labelling via mutual nearest neighbours."""
    result = {}
    for f, points in xyz.items():
        mask = truth["frame"] == f
        pos = truth["pos_mm"][mask]
        ids = truth["particle_id"][mask]
        d, j = cKDTree(pos).query(points)
        mutual = cKDTree(points).query(pos)[1][j] == np.arange(len(points))
        result[f] = np.where(mutual & (d <= tolerance), ids[j], -1)
    return result


def visibility(root, truth):
    """Only used for scoring. A shared component contains >=2 projected centres."""
    bg = cv2.imread(str(root / "truth/background_median.tif"), 0)
    merged = np.zeros((401, int(truth["particle_id"].max()) + 1), bool)
    clean = np.zeros_like(merged, dtype=np.int8)
    for f in range(1, 401):
        raw = cv2.imread(str(root / f"syn1/test/img/syn_{f:06d}.tif"), 0)
        mask = (cv2.subtract(raw, bg) > 40).astype("uint8")
        sel = truth["frame"] == f
        xy = truth["pixel_xy_per_cam"][sel].reshape(-1, 4, 2)
        for c, (x, y) in enumerate(((0, 0), (512, 0), (512, 512), (0, 512))):
            _, components = cv2.connectedComponents(mask[y : y + 512, x : x + 512])
            # Renderer stamps truth coordinates at (x - 0.5, y - 0.5).
            q = np.rint(xy[:, c] - 0.5)
            valid = ((q >= 0) & (q < 512)).all(1)
            ids = truth["particle_id"][sel][valid]
            lab = components[tuple(q[valid].astype(int).T[::-1])]
            n = np.bincount(lab, minlength=1)
            n[0] = 0
            merged[f, ids] |= n[lab] > 1
            clean[f, ids] += n[lab] == 1
    return merged, clean


def assess(edges, ids, merged):
    correct = switch = unknown = shared = 0
    for f, i, g, j in edges:
        a, b = ids[f][i], ids[g][j]
        if min(a, b) < 0:
            unknown += 1
        elif a != b:
            switch += 1
        else:
            correct += 1
            shared += int(merged[f + 1 : g, a].any())
    return dict(
        total=len(edges), correct=correct, switch=switch, unknown=unknown, shared=shared
    )


def episodes(ids, merged, clean):
    """Bracketed intervals of low visibility containing a merge (including misses)."""
    good = clean >= 3
    first, last = min(ids), max(ids)
    events = []
    lookup = {t: {p: i for i, p in enumerate(a) if p >= 0} for t, a in ids.items()}
    for p in np.flatnonzero(merged[first : last + 1].any(axis=0)):
        ts = np.flatnonzero(good[first : last + 1, p]) + first
        for f, g in zip(ts[:-1], ts[1:]):
            if g == f + 1:
                continue
            count = int(merged[f + 1 : g, p].sum())
            if count:
                events.append((f, lookup[f].get(p), g, p, count))
    return events


def connected(events, ids, successor):
    recovered = frames = 0
    for t, i, stop, pid, count in events:
        while t < stop and (t, i) in successor:
            t, i = successor[t, i]
            if ids[t][i] != pid:
                break
        else:
            if t == stop:
                recovered += 1
                frames += count
    return dict(events=recovered, affected_frames=frames)


def print_fingerprint(methods, lo):
    import hashlib
    import sys

    for k, edges in methods.items():
        digest = hashlib.sha256(np.asarray(edges, dtype="<i8").tobytes()).hexdigest()
        print(lo, k, len(edges), digest, file=sys.stderr)


def run(root):
    from .support import path_evidence

    run_dir = root / "syn1/test"
    xyz, edges, pixels = reference.load_reference(run_dir, 1, 400)
    desc = appearance.features(run_dir, pixels)
    light = path_evidence(run_dir, pixels)

    def endpoint(f, i, g, j):
        return appearance.distance(desc[f][i], desc[g][j])

    truth = dict(np.load(root / "truth/truth.npz"))
    merged, clean = visibility(root, truth)
    for lo in (1, 101, 201, 301):
        hi = lo + 99
        x = {t: xyz[t] for t in range(lo, hi + 1)}
        e = {edge for edge in edges if lo <= edge[0] and edge[2] <= hi}
        methods = {
            "stored": [],
            "stock04": stock(x, e, 0.4, True),
            "stock08": stock(x, e, 0.8, False),
        }
        for name, evidence, weight in (
            ("motion", None, 0),
            ("patch", endpoint, 0.5),
            ("light", light, 5),
        ):
            ranked = rank_joins(x, e, evidence, weight)
            for tag in ("04", "08"):
                budget = len(methods["stock" + tag])
                methods[name + tag] = [r[1:] for r in ranked[:budget]]
        print_fingerprint(methods, lo)
        for tol in (0.5, 0.35):
            ids = labels(x, truth, tol)
            events = episodes(ids, merged, clean)
            original = {(t, i): (u, j) for t, i, u, j in e}
            occupied = set(original.values())
            scores = {}
            for name, added in methods.items():
                nxt = original.copy()
                used = occupied.copy()
                for f, i, g, j in added:
                    assert (f, i) not in nxt and (g, j) not in used and g - f in (2, 3)
                    nxt[f, i] = g, j
                    used.add((g, j))
                scores[name] = {
                    **assess(added, ids, merged),
                    **connected(events, ids, nxt),
                }
            print(
                json.dumps(
                    dict(
                        start=lo,
                        mm=tol,
                        events=len(events),
                        affected_frames=sum(v[-1] for v in events),
                        scores=scores,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Synthetic-CompleteTest directory")
    run(parser.parse_args().root)
