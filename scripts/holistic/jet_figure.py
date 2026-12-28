"""Recreate review panels from the experimental camera, with equal display levels."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from PIL import Image


def plot(base):
    fig, axs = plt.subplots(2, 4, figsize=(10.5, 6))
    fig.subplots_adjust(
        left=0.09, right=0.98, bottom=0.14, top=0.81, hspace=0.32, wspace=0.08
    )
    fig.text(
        0.09,
        0.93,
        "Water jet   /   Does camera 3 see the predicted particle?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.09,
        0.874,
        "The ring marks a 3 px search radius. Each panel shows a 41 × 41 px crop at the same grey scale.",
        fontsize=10,
    )
    for row, i in enumerate((6, 7)):
        path = base / f"hp{i}/r2"
        records = np.loadtxt(path / "candidates.csv", delimiter=",", ndmin=2)
        for j, hit in enumerate((True, False)):
            sample = records[
                (records[:, 6] == hit)
                & (records[:, 4] > 48)
                & (records[:, 4] < 2255)
                & (records[:, 5] > 24)
                & (records[:, 5] < 1695)
            ]
            item = sample[np.argsort(sample[:, 7])[len(sample) // 2]]
            t = int(item[0])
            img = np.asarray(Image.open(path / f"img/cam3/{t:08d}.tif"))
            for k, offset in enumerate((0, 24)):
                ax = axs[row, 2 * j + k]
                u, v = item[4:6] - 0.5 + [offset, 0]
                x, y = np.round([u, v]).astype(int)
                ax.imshow(
                    img[y - 20 : y + 21, x - 20 : x + 21],
                    cmap="gray",
                    vmin=32,
                    vmax=210,
                    interpolation="nearest",
                )
                ax.add_patch(
                    Circle(
                        (20 + u - x, 20 + v - y),
                        3,
                        fill=False,
                        lw=1.35,
                        color=("#31d5c4" if hit else "#ffb04b")
                        if k == 0
                        else "#bfccec",
                    )
                )
                ax.axis("off")
                if k == 0:
                    ax.set_title(
                        ("Hit" if hit else "Miss") + f"  ·  frame {t}", fontsize=10
                    )
                else:
                    ax.set_title("Control  +24 px", fontsize=10)
        axs[row, 0].text(
            -0.13,
            0.5,
            f"Sequence {i}",
            transform=axs[row, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
        )
    fig.text(
        0.09,
        0.061,
        "Examples use the median contrast within each class, away from image edges. The seed tracks used all four cameras.",
        fontsize=9,
    )
    fig.savefig(Path(__file__).with_name("jet-check.png"), dpi=150)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
