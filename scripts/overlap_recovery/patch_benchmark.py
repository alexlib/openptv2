"""Fixed-budget comparison. Fit on 1–100, score three later blocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import benchmark as bm
from .patch_score import patch_evidence
from .templates import learn


def run(root):
    d = root / "syn1/test"
    xyz, edges, pixels = bm.reference.load_reference(d, 1, 400)
    lib = learn(d, {t: pixels[t] for t in range(1, 101)})
    previous = {
        (v["start"], v["mm"]): v
        for v in map(
            json.loads,
            Path(__file__).with_name("results.jsonl").read_text().splitlines(),
        )
    }
    frozen = {}
    for lo in (101, 201, 301):
        x = {t: xyz[t] for t in range(lo, lo + 100)}
        e = {r for r in edges if r[0] in x and r[2] in x}
        score = patch_evidence(d, pixels, e, lib)
        methods = {}
        for k, name in enumerate(("light", "peak", "matched", "conditional")):
            ranking = bm.rank_joins(x, e, lambda *args, k=k: score(*args)[k], 5)
            for tag in ("04", "08"):
                n = previous[lo, 0.5]["scores"]["stock" + tag]["total"]
                assert len(ranking) >= n
                methods[name + tag] = [row[1:] for row in ranking[:n]]
        frozen[lo] = (x, e, methods)
    # Identities and visibility enter only after all proposals have been fixed.
    truth = dict(np.load(root / "truth/truth.npz"))
    merged, clean = bm.visibility(root, truth)
    for lo, (x, e, methods) in frozen.items():
        for tol in (0.5, 0.35):
            ids = bm.labels(x, truth, tol)
            events = bm.episodes(ids, merged, clean)
            original = {(t, i): (u, j) for t, i, u, j in e}
            occupied = set(original.values())
            scores = {}
            old = previous[lo, tol]["scores"]
            for name, added in methods.items():
                nxt = original.copy()
                used = occupied.copy()
                for f, i, g, j in added:
                    if (f, i) in nxt or (g, j) in used:
                        raise ValueError("endpoint reused")
                    nxt[f, i] = g, j
                    used.add((g, j))
                scores[name] = {
                    **bm.assess(added, ids, merged),
                    **bm.connected(events, ids, nxt),
                }
                if name.startswith("light") and scores[name] != old[name]:
                    raise ValueError("centre-pixel reference drift")
            scores.update(
                {k: v for k, v in old.items() if k.startswith(("motion", "stock"))}
            )
            print(
                json.dumps(
                    dict(
                        start=lo,
                        mm=tol,
                        training_counts=np.asarray(lib.counts).tolist(),
                        events=len(events),
                        scores=scores,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
