"""Display measured camera intensities on fixed pixel axes for five-frame examples."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def draw(root):
    fig, axes = plt.subplots(3, 5, figsize=(11.2, 7))
    fig.subplots_adjust(
        left=0.18, right=0.97, bottom=0.105, top=0.79, hspace=0.1, wspace=0.04
    )
    fig.text(
        0.03,
        0.925,
        "Does the intensity peak follow the predicted motion?",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.03,
        0.866,
        "Measured jet images   /   Cyan marks the predicted location in the omitted camera. Each panel follows the prediction.",
        fontsize=11,
    )
    for row, (seq, t, c, desc) in enumerate(
        [
            (6, 43, 2, "Isolated peak"),
            (6, 62, 0, "Bright neighbor"),
            (7, 80, 0, "Isolated peak"),
        ]
    ):
        folder = root.parent / "jet_cal" / ("conventional" if seq == 6 else "sequence7")
        df = pd.read_csv(root / f"paths{seq}.csv")
        r = df.query('t==@t and c==@c and kind=="moving" and shared==1').iloc[0]
        for k, ax in enumerate(axes[row]):
            f = t + k - 2
            im = np.asarray(Image.open(folder / "img" / f"cam{c}" / f"{f:08d}.tif"))
            u, v = r.u + (k - 2) * r.du, r.v + (k - 2) * r.dv
            x, y = int(u), int(v)
            ax.imshow(
                im[y - 13 : y + 14, x - 18 : x + 19],
                vmin=35,
                vmax=255,
                cmap="gray",
                interpolation="nearest",
            )
            ax.add_patch(
                plt.Circle(
                    (17.5 + u - x, 12.5 + v - y),
                    3.7,
                    fill=False,
                    color="#28e6ec",
                    lw=1.25,
                )
            )
            ax.set_axis_off()
            if not row:
                ax.set_title(
                    ["t − 2", "t − 1", "t", "t + 1", "t + 2"][k], weight="bold"
                )
            if not k:
                ax.text(
                    -0.065,
                    0.5,
                    f"{desc}\nSequence {seq}  ·  cam{c}\nFrame {t}",
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=10,
                    linespacing=1.55,
                )
    fig.text(
        0.03,
        0.045,
        "37 × 27 pixels per panel   /   Fixed grayscale range 35–255   /   Circle radius 3.7 px for visibility. The peak test uses the central 3 × 3 pixels.",
        fontsize=10,
    )
    fig.savefig(Path(__file__).with_name("temporal-peaks.png"), dpi=155)


if __name__ == "__main__":
    draw(Path(sys.argv[1]).resolve())
