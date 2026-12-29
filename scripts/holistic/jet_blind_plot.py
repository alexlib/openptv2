"""Motion-centered TIFF crops from the four-neighbor interpolation test."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
from scipy.spatial import cKDTree

from openptv2.storage import RunStore
from scripts.holistic.jet_blind import paths


def main(root):
    p = root.parent / "jet_audit/False"
    s = RunStore(p / "res/run.zarr", mode="r")
    data = pd.read_csv(root / "blind6.csv")
    fig, axes = plt.subplots(2, 5, figsize=(10, 5.3))
    fig.subplots_adjust(
        left=0.09, right=0.99, top=0.78, bottom=0.115, wspace=0.045, hspace=0.31
    )
    fig.text(
        0.09,
        0.92,
        "Camera 3   /   Can the neighboring frames predict the center?",
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.09,
        0.857,
        "The cyan ring follows a straight path fitted without the middle image. Orange marks the measured center.",
        fontsize=10,
    )
    for n, t in enumerate([8, 37]):
        r = data[(data.frame == t) & (data.camera == 3)].iloc[0]
        uv = np.array([r.x, r.y])
        a, b, c, d = [
            np.array([(z.x, z.y) for z in s.read_targets(3, t + k)])
            for k in [-2, -1, 1, 2]
        ]
        pred = paths([a, b, c, d])
        mid = pred[np.linalg.norm(pred - uv, axis=1).argmin()]
        i, j = np.where(
            np.linalg.norm(b[:, None] + c[None, :] - 2 * mid, axis=2) < 1e-5
        )
        assert len(i) == 1
        v = (c[j[0]] - b[i[0]]) / 2
        for ax, k in zip(axes[n], range(-2, 3)):
            center = mid + v * k
            x, y = np.floor(center).astype(int)
            img = np.asarray(Image.open(p / f"img/cam3/{t + k:08d}.tif"))
            ax.imshow(
                img[y - 17 : y + 18, x - 17 : x + 18],
                cmap="gray",
                vmin=24,
                vmax=255,
                interpolation="nearest",
            )
            ax.add_patch(
                Circle(center - [x, y] + 16.5, 5, fill=False, color="#29e3eb", lw=1)
            )
            if k == 0:
                ax.plot(
                    *(uv - [x, y] + 16.5), marker="+", color="#fa7610", ms=11, mew=2
                )
            ax.set_title(
                f"{t + k}" if k else f"Frame {t} · {r.err:.2f} px",
                fontsize=10,
                weight="bold" if k == 0 else "normal",
            )
            ax.axis("off")
        axes[n, 0].text(
            -0.18,
            0.5,
            "Example " + str(n + 1),
            transform=axes[n, 0].transAxes,
            ha="center",
            va="center",
            rotation=90,
            weight="bold",
        )
    fig.text(
        0.09,
        0.04,
        "Sequence 6   ·   35 × 35 px per crop   ·   The center frame was withheld from the path prediction.",
        fontsize=9,
    )
    fig.savefig(root / "camera3.png", dpi=145)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
