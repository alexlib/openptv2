import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.holistic.jet_check import chains, read


def edges(p, rev):
    a = read(p)
    if rev:
        a[:, 1] = 101 - a[:, 1]
    groups = chains(a)
    return {
        (int(x[1]), *np.round(x[2:], 5), *np.round(y[2:], 5))
        for g in groups
        for x, y in zip(g, g[1:])
    }


if __name__ == "__main__":
    tmp = sys.argv[1]
    sets = []
    for rev in [True, False]:
        src = Path(sys.argv[2]).resolve()
        p = Path(tmp) / str(rev)
        shutil.copytree(src / "cal", p / "cal")
        shutil.copy2(src / "parameters_Run1.yaml", p)
        (p / "res").mkdir()
        for i in range(4):
            d = p / f"img/cam{i}"
            d.mkdir(parents=True)
            for f in range(1, 101):
                (d / f"{f:08d}.tif").symlink_to(
                    src / f"img/cam{i}/{(101 - f if rev else f):08d}.tif"
                )
        with (p / "run.log").open("w") as log:
            subprocess.run(
                [
                    "openptv2-batch",
                    str(p / "parameters_Run1.yaml"),
                    "--first",
                    "1",
                    "--last",
                    "100",
                    "--tracker",
                    "two_phase",
                    "--direction",
                    "both",
                    "--holistic-rounds",
                    "0",
                    "--no-shared-correction",
                ],
                check=True,
                stdout=log,
                stderr=log,
            )
        sets.append(edges(p, rev))
        print(rev, len(sets[-1]), flush=True)
    x, y = sets
    print(len(x & y), len(x | y), len(x - y), len(y - x))
