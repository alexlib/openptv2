"""Compare each ablation with the stock gap repair at the same join budget."""

import json
import sys
from collections import Counter


def compare(rows, candidate):
    passed = True
    for tol in (0.5, 0.35):
        blocks = sorted(
            (r for r in rows if r["mm"] == tol and r["start"] > 100),
            key=lambda r: r["start"],
        )
        if [r["start"] for r in blocks] != [101, 201, 301]:
            raise ValueError("Expected three evaluation blocks")
        for tag in ("04", "08"):
            delta = Counter()
            for r in blocks:
                a, b = (r["scores"][method + tag] for method in (candidate, "stock"))
                if a["total"] != b["total"]:
                    raise ValueError("Unmatched join counts")
                delta.update(a)
                delta.subtract(b)
            ok = (
                delta["events"] > 0
                and delta["affected_frames"] > 0
                and delta["switch"] <= 0
                and delta["correct"] >= 0
            )
            print(candidate, tol, tag, "PASS" if ok else "FAIL", dict(delta))
            passed &= ok
    return passed


if __name__ == "__main__":
    with open(sys.argv[1]) as stream:
        results = [json.loads(line) for line in stream]
    for variant in ("motion", "patch"):
        compare(results, variant)
    sys.exit(0 if compare(results, "light") else 1)
