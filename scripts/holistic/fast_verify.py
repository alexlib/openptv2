"""Compare identical frozen proposals through both implementations."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .anchorless import paths
from .fast_graph import Graph
from .motion_stereo import project
from .rank_data import extra
from .rank_trial import edges, filter_pool, nodes, protect
from .role_test import detect


def verify(d, uv, weak, cs, cp, jet):
    a, b, p = (d[k] for k in ("start", "ids", "pos"))
    pool = list(zip(a, b, p, strict=True))
    px = project(p.reshape(-1, 3), cs, cp).reshape(*b.shape, 2)
    start = perf_counter()
    start0 = start
    full = extra(pool, uv, weak, cs, cp, jet)
    split = perf_counter()
    old = list(paths(pool, 0))
    mask = protect(pool, filter_pool(full, "absence"), nodes(old))
    ref = list(paths([x for x, m in zip(pool, mask, strict=True) if m], 0))
    original = perf_counter() - split
    np.testing.assert_array_equal(
        mask, protect(pool, filter_pool(d, "absence"), nodes(old))
    )
    start = perf_counter()
    graph = Graph(a, b, p)
    used, runs = graph.assemble()
    middle = perf_counter()
    keep = graph.select(used, px, uv, weak, jet)
    filtered = perf_counter()
    result = graph.chains(graph.assemble(keep)[1])
    end = perf_counter()
    np.testing.assert_array_equal(mask, keep)
    assert edges(old) == edges(graph.chains(runs))
    assert edges(ref) == edges(result)
    return dict(
        windows=len(a),
        unprotected=int((~used[graph.index].any(1)).sum()),
        discard=int((~keep).sum()),
        links=len(edges(result)),
        reference_ms=1000 * original,
        evidence_ms=1000 * (split - start0),
        fast_ms=1000 * (end - start),
        select_ms=1000 * (filtered - middle),
    )


def run(root):
    rows = []
    cache = {}
    for path in sorted((root.parent / "rank24").glob("*.npz")):
        s, t, c = map(int, path.stem.split("_"))
        with np.load(path) as data:
            d = dict(data)
        if (s, t) not in cache:
            cache.clear()
            cache[s, t] = detect(root, s, t, int(d["n"]))
        cp, cs, uv, weak = cache[s, t]

        def select(frame):
            return [v for i, v in enumerate(frame) if i != c]

        row = verify(
            d, list(map(select, uv)), list(map(select, weak)), select(cs), cp, bool(s)
        )
        rows.append(dict(seq=s, first=t, omit=c, **row))
        print(path.name, row, flush=True)
        pd.DataFrame(rows).to_csv(root / "verify.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
