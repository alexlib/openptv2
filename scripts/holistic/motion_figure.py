"""Pair ranking and position accuracy from the motion-stereo experiments."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(root):
    data = json.loads((root / "pair_scores.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.20, top=0.7, wspace=0.95)
    colors = ["#566881", "#009478"]
    a, b = axes
    for i, (name, label) in enumerate(
        [("geometry", "Geometry"), ("velocity", "Geometry + motion")]
    ):
        r = data[name]
        for k, key in enumerate(["first", "five"]):
            val = 100 * r[key] / r["positive"]
            a.barh(k * 3 + i, val, height=0.78, color=colors[i])
            a.text(val + 1, k * 3 + i, f"{val:.1f}%", va="center", fontsize=10)
    a.set_yticks([0, 1, 3, 4], ["Geometry", "Geometry + motion"] * 2)
    a.set_xlim(0, 111)
    a.set_ylim(5.1, -1.4)
    a.text(0, -0.78, "First choice", weight="bold")
    a.text(0, 2.23, "Among first five", weight="bold")
    a.set_title("Correct camera partner", loc="left", weight="bold", pad=10)
    a.set_xlabel("Share of 25,197 labelled matches (%)")
    w = np.load(root / "window.npy")
    w = w[w[:, 1] >= 0]
    vals = (
        np.median(np.c_[w[:, 12:15], np.where(w[:, 2] > 0, w[:, 14], w[:, 12])], axis=0)
        * 1000
    )
    b.barh(
        range(4), vals, color=[colors[0], "#be733a", "#be733a", colors[1]], height=0.61
    )
    b.set_yticks(
        range(4),
        ["Original 3D point", "Linear, all", "Quadratic, all", "Quadratic, gated"],
    )
    b.invert_yaxis()
    b.set_xlim(0, 4.3)
    for i, v in enumerate(vals):
        b.text(v + 0.06, i, f"{v:.2f}", va="center")
    b.set_title("Median position error", loc="left", weight="bold", pad=10)
    b.set_xlabel("Error on matched points (µm)")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.text(
        0.04,
        0.88,
        "Image motion helps rank matches. Refitting every point hurts accuracy.",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.04,
        0.79,
        "Synthetic test_STB   /   10 test windows   /   Both panels use fixed candidate populations.",
        fontsize=10,
    )
    fig.savefig(Path(__file__).with_name("motion-stereo.png"), dpi=155)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
