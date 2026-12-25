"""Audit skipped-image support on Synthetic-CompleteTest frames 101–200.

Run python -m scripts.overlap_recovery.crowding ROOT. No truth enters ranking.
Peak means the largest centre-minus-local-median contrast among sampled
camera/time positions for each bridge, before clipping. Ties retain the
earliest frame then lowest camera. Near means within 1.5 px of that pixel.
"""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree

from .benchmark import labels
from .predict import ranked
from .reference import load_reference
from .support import path_evidence


def audit(root):
    run = root / "syn1/test"
    xyz, edges, pixels = load_reference(run, 101, 200)
    proposals = ranked(xyz, edges, path_evidence(run, pixels), 5)
    truth = dict(np.load(root / "truth/truth.npz"))
    ids = labels(xyz, truth, 0.50)
    cfg = yaml.safe_load((run / "parameters_Run1.yaml").read_text())
    pattern = cfg["sequence"]["base_name"][0]
    order = cfg["ptv"]["splitter_order"]

    @lru_cache(maxsize=100)
    def image(t):
        return cv2.imread(str(run / (pattern % t)), 0)

    @lru_cache(maxsize=400)
    def tree(t, c):
        keep = truth["frame"] == t
        xy = truth["pixel_xy_per_cam"][keep].reshape(-1, 4, 2)[:, c]
        valid = np.isfinite(xy).all(axis=1)
        return cKDTree(xy[valid]), truth["particle_id"][keep][valid]

    def samples(f, i, g, j):
        # Match support.path_evidence exactly. Stored truth uses corner-origin
        # coordinates; the renderer stamps (x - .5, y - .5) in array indices.
        a, b = pixels[f][i] - 0.5, pixels[g][j] - 0.5
        for t in range(f + 1, g):
            for c, (x, y) in enumerate(a + (b - a) * ((t - f) / (g - f))):
                if not (3 <= x < 508 and 3 <= y < 508):
                    continue
                u, v = round(x), round(y)
                col, row = u + 512 * (order[c] % 2), v + 512 * (order[c] // 2)
                patch = image(t)[row - 3 : row + 4, col - 3 : col + 4]
                contrast = float(patch[3, 3]) - np.median(patch)
                kd, pids = tree(t, c)
                near = kd.query_ball_point([u + 0.5, v + 0.5], 1.5)
                yield contrast, set(pids[near])

    def record(counts, light, nearby, endpoints):
        counts["total"] += 1
        counts[("empty", "single", "multiple")[min(2, len(nearby))]] += 1
        if nearby and endpoints.isdisjoint(nearby) and -1 not in endpoints:
            counts["other_only"] += 1
        if light <= 0:
            counts["nonpositive"] += 1

    rows = {}
    for index, (_, f, i, g, j) in enumerate(proposals, 1):
        a, b = ids[f][i], ids[g][j]
        label = "unknown" if min(a, b) < 0 else "confirmed" if a == b else "switch"
        data = list(samples(f, i, g, j))
        for group in [label, "all"]:
            summary = rows.setdefault(
                group, {k: Counter() for k in ("peak", "samples", "strong")}
            )
            if not data:
                summary["peak"]["missing"] += 1
                continue
            record(summary["peak"], *max(data, key=lambda x: x[0]), {a, b})
            for light, nearby in data:
                record(summary["samples"], light, nearby, {a, b})
                if light >= 100:  # full support under path_evidence
                    record(summary["strong"], light, nearby, {a, b})
        if index in (1026, 1145, len(proposals)):
            print(json.dumps({"budget": index, "results": rows}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
