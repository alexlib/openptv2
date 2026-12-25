"""Check blind exports against the recorded synthetic scores in a separate pass."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import benchmark, natural, reference


def verify(root, folder):
    truth = dict(np.load(root / "Synthetic-CompleteTest/truth/truth.npz"))
    report = Path(__file__).with_name("residual.jsonl")
    for row in map(json.loads, report.read_text().splitlines()):
        if row["name"] != "syn":
            continue
        lo = row["first"]
        x, e, _ = reference.load_reference(
            root / "Synthetic-CompleteTest/syn1/test", lo, lo + 99
        )
        short = benchmark.stock(x, e, 0.4, True)
        original = e.union(short)
        predictions = json.loads((folder / f"joins-{lo}.json").read_text())
        for method, ranking in predictions.items():
            assert len(ranking) == row["ranked"][method]
            added = [tuple(v[1:]) for v in ranking]
            graph = original.union(added)
            assert (
                len({edge[:2] for edge in graph})
                == len(graph)
                == len({edge[2:] for edge in graph})
            )
            assert all(4 <= g - f <= 18 for f, i, g, j in added)
            assert ranking == sorted(ranking)
            for tol in (0.35, 0.5):
                ids = benchmark.labels(x, truth, tol)
                for size, table in row["results"].items():
                    got = natural.synthetic_score(added[: int(size)], ids)
                    expected = table[method][str(tol)]
                    assert all(got[k] == expected[k] for k in got)
        print(f"{lo}: all exported rankings passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    verify(args.root, args.folder)
