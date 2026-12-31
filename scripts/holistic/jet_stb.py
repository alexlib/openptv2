"""Translate the calibrated projection to OpenLPT polynomials and run its CLI."""

import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .projection import fit


def setup(source, dest, binary, last=100, threshold=70, *, first=1, fps=75):
    project = fit(source, None, None)
    dest.mkdir(parents=True)
    (dest / "out").mkdir()
    rng = np.random.default_rng(31)
    lo, hi = [-10, -25, -60], [95, 65, 60]
    train = rng.uniform(lo, hi, (5000, 3))
    test = rng.uniform(lo, hi, (1000, 3))
    y = project(train) - 0.5
    yt = project(test) - 0.5
    powers = np.array([t for t in product(range(8), repeat=3) if sum(t) <= 7])

    def design(x):
        return np.prod((x[:, None, :] / 60) ** powers, axis=2)

    a, b = design(train), design(test)
    errors = []
    for i in range(4):
        coef = np.linalg.lstsq(a, y[:, i], rcond=None)[0]
        visible = ((yt[:, i] >= 0) & (yt[:, i] < [2304, 1720])).all(axis=1)
        err = np.linalg.norm(b @ coef - yt[:, i], axis=1)[visible]
        errors.append(np.percentile(err, [50, 95, 100]).tolist())
        print(i, errors[-1], flush=True)
        if not err.max() < 0.25:
            raise ValueError("Projection discrepancy")
        lines = ["POLYNOMIAL", "None", "1720,2304", "REF_Z,-50,50", str(len(powers))]
        for axis in range(2):
            for p, k in zip(powers, coef[:, axis]):
                lines.append(",".join(map(str, [k / 60.0 ** p.sum(), *p])))
        (dest / f"cam{i}.txt").write_text("\n".join(lines) + "\n")
        (dest / f"list{i}.txt").write_text(
            "".join(
                str(source / f"img/cam{i}/{t:08d}.tif") + "\n"
                for t in range(first, last + 1)
            )
        )
    lines = [
        f"0,{last - first}",
        str(fps),
        "6",
        "4",
        *[f"cam{i}.txt,255" for i in range(4)],
        *[f"list{i}.txt" for i in range(4)],
        "-10,95,-25,65,-60,60",
        ".035",
        str(dest / "out") + "/",
        "Tracer",
        "tracerConfig.txt",
        "0,-1",
    ]
    (dest / "config.txt").write_text("\n".join(lines) + "\n")
    (dest / "tracerConfig.txt").write_text(
        f"20\n4\n150\n0.25\n21\n21\n21\n140\n2\n4\n0.1\n2.5\n3\n1\n2\n{threshold}\n3\n"
    )
    with (dest / "stdout.log").open("w") as log:
        start = perf_counter()
        subprocess.run(
            [str(binary), "config.txt"],
            cwd=dest,
            env=dict(os.environ, OMP_THREAD_LIMIT="6"),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=240,
            check=True,
        )
        wall = perf_counter() - start
    (dest / "time.json").write_text(
        json.dumps(dict(wall=wall, projection_error=errors))
    )
    print("OpenLPT wall", wall)


if __name__ == "__main__":
    setup(*(Path(x).resolve() for x in sys.argv[1:4]), *map(int, sys.argv[4:]))
