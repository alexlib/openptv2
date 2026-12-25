"""Describe paired errors. A positive margin means the labelled pairing won."""

import json
import sys
from pathlib import Path

import numpy as np


def summary(path):
    rows = list(map(json.loads, Path(path).read_text().splitlines()))
    out = {}
    for lag in sorted({r["dt"] for r in rows}) + [None]:
        group = [r for r in rows if lag is None or r["dt"] == lag]
        m = np.array([r["margin"] for r in group])
        out[str(lag or "total")] = dict(
            n=len(m),
            wrong=(m < 0).sum(0).tolist(),
            ties=(m == 0).sum(0).tolist(),
            fixed_motion_errors=((m[:, 0, None] < 0) & (m > 0)).sum(0).tolist(),
            new_errors=((m[:, 0, None] > 0) & (m < 0)).sum(0).tolist(),
        )
    return out


if __name__ == "__main__":
    print(
        json.dumps({Path(path).stem: summary(path) for path in sys.argv[1:]}, indent=2)
    )
