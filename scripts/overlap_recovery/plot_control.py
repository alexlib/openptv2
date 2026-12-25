"""Plot measured midpoint errors for slow and fast continuous observations."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot():
    base = Path(__file__).parent
    data = json.loads((base / "adaptive-control.json").read_text())["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, sharey="col")
    fig.subplots_adjust(
        top=0.79, left=0.095, right=0.91, hspace=0.38, wspace=0.33, bottom=0.19
    )
    navy = "#142d42"
    fig.text(
        0.045, 0.935, "Where does curvature help?", weight="bold", color=navy, size=19
    )
    fig.text(
        0.045,
        0.885,
        "Median error at the withheld midpoint   •   Experimental 2D tracks   •   Lower is better",
        color="#41576a",
        size=11.5,
    )
    for r, run in enumerate(("wp1", "wp2")):
        for c, group in enumerate(("slow", "fast")):
            ax = axes[r, c]
            rows = [data[run]["spans"][str(s)][group]["pooled"] for s in (6, 18, 36)]
            ax.set_title(
                run.upper()
                + "    /    "
                + ["Below 0.5 px per frame", "At least 0.5 px per frame"][c],
                loc="left",
                size=11,
                weight="bold",
                color=navy,
            )
            for k, (label, color, marker) in enumerate(
                [
                    ("Straight", "#415670", "o"),
                    ("Cubic", "#c35b27", "s"),
                    ("Adaptive", "#008474", "D"),
                ]
            ):
                val = [row["median"][k] for row in rows]
                ax.plot(
                    [6, 18, 36],
                    val,
                    color=color,
                    marker=marker,
                    ms=5,
                    lw=2,
                    ls=["-", "--", "-"][k],
                    label=label,
                )
                offset = [-4, 4, 4][k] if not c else [0, 6, -6][k]
                ax.annotate(
                    f"{val[-1]:.3f}",
                    (36, val[-1]),
                    xytext=(8, offset),
                    textcoords="offset points",
                    va="center",
                    color=color,
                    fontsize=9,
                )
            ax.set_ylim(0, [0.29, 1][c])
            ax.set_xlim(3, 41)
            ax.set_xticks([6, 18, 36])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            ax.tick_params(labelsize=9)
            ax.set_ylabel("Error (px)", color=navy, fontsize=10)
            if r:
                ax.set_xlabel("Endpoint separation (frame intervals)", size=10)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.056),
        frameon=False,
    )
    fig.text(
        0.5,
        0.026,
        "The two columns use different vertical scales. Only continuously matched images enter this check.",
        ha="center",
        size=9.5,
        color="#40576a",
    )
    fig.savefig(base / "Midpoint-validation.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot()
