"""Aggregate role rotations without exporting trajectory records."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def collect(root, pattern, n):
    files = sorted(root.glob(pattern))
    assert len(files) == n
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def summary(root, dest):
    dest.mkdir(exist_ok=True)
    jet = collect(root, "roles_[67]*.csv", 48)
    stb = collect(root, "roles_0*.csv", 72)
    for df in (jet, stb):
        assert (
            df[["a", "b", "confirm", "validate"]].apply(lambda x: len(set(x)), axis=1)
            == 4
        ).all()
        assert not (df.strong & ~df.real).any()
        df["interior"] = df.inside & df.test_inside
        df["vote"] = np.select(
            [df.strong, df.real], ["strong", "extra"], default="none"
        )
    keys = ["seq", "first", "a", "b", "confirm", "validate", "interior", "vote"]
    jet["tracks"] = 1
    jet["empty"] = ~(jet.any_hit | jet.test_any_hit)
    jet.groupby(keys)[
        ["tracks", "test_real", "test_strong", "test_shift", "empty"]
    ].sum().to_csv(dest / "jet.csv")
    jet.groupby(keys[:4]).ms.first().to_csv(dest / "pair_time.csv")
    stb["tracks"] = 1
    stb["empty"] = ~(stb.any_hit | stb.test_any_hit)
    stb.groupby(keys + ["test_real", "empty"])[
        ["tracks", "correct", "switch", "unmatched"]
    ].sum().to_csv(dest / "synthetic.csv")
    paired = collect(root, "paired_*.csv", 9)
    paired["tracks"] = 1
    paired.groupby(["first", "fixed", "votes", "visible", "any_hit"])[
        ["tracks", "correct", "switch", "unmatched"]
    ].sum().to_csv(dest / "residual.csv")
    checks = collect(root, "check_*.csv", 9)
    assert not checks.isna().any().any()
    checks.to_csv(dest / "recheck.csv", index=False)


if __name__ == "__main__":
    summary(Path(sys.argv[1]), Path(sys.argv[2]))
