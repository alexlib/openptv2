"""Compare competing partners from complementary camera pairs with a joint fit."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from openptv2.loco import project_pixels
from openptv2.recorrespond import load_parameters
from openptv2.storage import RunStore


def main(root):
    src = root / "False"
    s = RunStore(src / "res/run.zarr", mode="r")
    cp, _, cs, _ = load_parameters(src / "parameters_Run1.yaml")
    df = pd.read_csv(root / "disputed.csv")
    pairs = set()
    records = []
    for order, name in [("original", "reverse"), ("reversed", "both")]:
        raw = np.load(root / f"jet_{name}.npy")
        for _, row in df[
            (df.order == order) & (df.reason == "competing_partner")
        ].iterrows():
            f = int(row.frame)
            i = cKDTree(s.read_correspondences(f)[0]).query([row.x, row.y, row.z])[1]
            j = cKDTree(s.read_correspondences(f + 1)[0]).query(
                [row.x_next, row.y_next, row.z_next]
            )[1]
            for _, k, l in raw[raw[:, 0] == f]:
                if k == i and l != j:
                    pairs.add((f + 1, *sorted([j, l])))
                if l == j and k != i:
                    pairs.add((f, *sorted([i, k])))

    def proj(x):
        return np.array([project_pixels(x[None, :], c, cp)[0] for c in cs])

    for t, i, j in sorted(pairs):
        x, ids = s.read_correspondences(t)
        mask = ids[[i, j]] >= 0
        gap = np.linalg.norm(x[i] - x[j])
        cams = ["".join(map(str, np.where(m)[0])) for m in mask]
        if not ((mask.sum(0) == 1).all() and (mask.sum(1) == 2).all()):
            records.append([t, i, j, *cams, gap, np.nan, np.nan])
            continue
        uv = np.array(
            [
                [a.x, a.y]
                for a in [
                    s.read_targets(c, t)[k] for c, k in enumerate(ids[[i, j]].max(0))
                ]
            ]
        )
        fit = least_squares(lambda z: (proj(z) - uv).ravel(), (x[i] + x[j]) / 2)
        e = np.linalg.norm(proj(fit.x) - uv, axis=1)
        records.append([t, i, j, *cams, gap, np.mean(e**2) ** 0.5, e.max()])
        if t == 8 and gap < 0.18:
            fig, axes = plt.subplots(1, 4, figsize=(10, 3.35))
            for c, ax in enumerate(axes):
                a = np.array(Image.open(src / f"img/cam{c}/{t:08d}.tif"))
                u, v = np.floor(uv[c]).astype(int)
                ax.imshow(
                    a[v - 13 : v + 14, u - 13 : u + 14],
                    cmap="gray",
                    vmin=20,
                    vmax=210,
                    interpolation="nearest",
                )
                for point, col in [(x[i], "#2bd7ff"), (x[j], "#ffad33")]:
                    px, py = proj(point)[c] - [u + 0.5, v + 0.5] + 13
                    ax.plot(px, py, "+", color=col, ms=12, mew=1.6)
                ax.set_title(f"Camera {c}")
                ax.axis("off")
            fig.subplots_adjust(
                left=0.02, right=0.98, bottom=0.15, top=0.78, wspace=0.05
            )
            fig.suptitle(
                "Jet, frame 8   |   Two reconstructions, 0.143 mm apart",
                weight="bold",
                fontsize=15,
            )
            fig.text(
                0.5,
                0.054,
                "Crosses mark projections from cameras 0 + 3 (blue) and 1 + 2 (orange). Each crop is 27 × 27 pixels.",
                ha="center",
                fontsize=10,
            )
            fig.savefig(root / "frame8.png", dpi=120)
    d = pd.DataFrame(
        records, columns="frame i j pair1 pair2 gap_mm rms_px max_px".split()
    )
    print(d.round(3).to_string(index=False))
    d.to_csv(root / "pairs.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
