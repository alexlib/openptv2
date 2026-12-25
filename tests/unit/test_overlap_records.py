"""Regression checks for recorded comparisons. These do not require raw data."""

import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "scripts/overlap_recovery"


def rows(filename):
    return list(map(json.loads, (DATA / filename).read_text().splitlines()))


def test_equal_span_records():
    data = rows("equal-span.jsonl")
    assert len(data) == 9
    for r in data:
        budget = r["stats"]["stock"]["joins"]
        assert all(s["covered"] == s["joins"] == budget for s in r["stats"].values())
    for tol in ["0.35", "0.5"]:

        def ids(key):
            return sum(
                (Counter(z["stats"][key][tol]) for z in data if z["dataset"] == "syn"),
                Counter(),
            )

        baseline, model = ids("stock"), ids("smooth")
        assert model["same"] > baseline["same"] and model["switch"] < baseline["switch"]
    for name in ("wp1", "wp2"):

        def weighted(key):
            return sum(
                z["stats"][key]["mean"] * z["stats"][key]["joins"]
                for z in data
                if z["dataset"] == name
            )

        assert weighted("smooth") > weighted("stock")


def test_masked_coverage_and_switch_counts():
    for filename, num in [("masked.jsonl", 54), ("additional.jsonl", 45)]:
        data = rows(filename)
        assert len(data) == num
        for row in data:
            for s in row["scores"].values():
                assert 0 <= s["same"] + s["different"] <= row["budget"] <= s["ranked"]
                assert (
                    s["same"] <= s["full_same"] <= row["in_pool"] <= row["continuous"]
                )
                if row["dataset"] == "syn":
                    assert s["correct"] + s["switch"] + s["unknown"] == row["budget"]
        long = [z for z in data if z["span"] == 36 and z["dataset"] == "syn"]

        def total(model, field):
            return sum(z["scores"][model][field] for z in long)

        assert total("combined", "correct") > total("smooth", "correct")
        assert total("combined", "switch") < total("smooth", "switch")
