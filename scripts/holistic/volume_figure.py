"""Cross-sequence validation of predicted camera positions."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(root):
    f = pd.read_csv(root / "faint.csv")
    tab = f.groupby("seq")[["raw", "strong", "constant", "image", "volume"]].median()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True)
    fig.subplots_adjust(left=0.22, right=0.96, bottom=0.17, top=0.71, wspace=0.19)
    fig.text(
        0.035,
        0.9,
        "Which correction predicts a faint peak in the fourth camera?",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.035,
        0.81,
        "Camera 2   /   Each model was fitted on the other recording. Lower error is better.",
        fontsize=11,
    )
    for i, (s, vals) in enumerate(tab.iterrows()):
        ax = axes[i]
        ax.barh(
            np.arange(5),
            vals,
            color=["#597189", "#bb622f", "#73aba5", "#73aba5", "#008471"],
            height=0.68,
        )
        ax.set_yticks(
            np.arange(5),
            [
                "No correction",
                "3D fit on assigned spots",
                "Constant from faint spots",
                "2D fit on faint spots",
                "3D fit on faint spots",
            ]
            if i == 0
            else [],
        )
        ax.invert_yaxis()
        ax.set_title(
            f"Sequence {s}   ·   {len(f[f.seq == s]):,} observations",
            fontsize=11,
            weight="bold",
            loc="left",
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        for k, z in enumerate(vals):
            ax.text(z + 0.02, k, f"{z:.3f}", va="center", fontsize=10)
        ax.set_xlim(0, 1.2)
        ax.set_xlabel("Median centroid prediction error (pixels)")
    fig.savefig(Path(__file__).with_name("volume-transfer.png"), dpi=150)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
