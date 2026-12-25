"""Plot the selected controlled pair from the local synthetic benchmark."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .swap import bm, curve, slope, view_reader

d = Path.home() / "Downloads/HiDImaging/Synthetic-CompleteTest/syn1/test"
x, e, p = bm.reference.load_reference(d, 107, 177)
prev = {(g, j): (f, i) for f, i, g, j in e}
nxt = {v: k for k, v in prev.items()}
f, g = 112, 172
first, last = [204, 769], [44, 818]
A, B = p[f][first] - 0.5, p[g][last] - 0.5
V = np.array([slope(f, i, prev, p) for i in first])
W = np.array([slope(g, i, nxt, p) for i in last])
views, order = view_reader(d)
truth = dict(np.load(d.parents[1] / "truth/truth.npz"))
ids = bm.labels(x, truth, 0.35)
print(ids[f][first], ids[g][last])
assert np.array_equal(ids[f][first], ids[g][last]) and min(ids[f][first]) >= 0
c = 3
fig = plt.figure(figsize=(11, 5.65), facecolor="white")
navy = "#153248"
fig.text(
    0.035,
    0.925,
    "Which particle continues on which path?",
    fontsize=20,
    weight="bold",
    color=navy,
)
fig.text(
    0.035,
    0.861,
    "Camera 4    /    Synthetic-CompleteTest    /    Endpoints at frames 112 and 172    /    12 ms apart",
    color="#536b7f",
    fontsize=11,
)
for col, t in enumerate(range(122, 172, 10)):
    im = views(t)[order[c]]
    left = 0.168 + 0.164 * col
    fig.text(
        left + 0.073,
        0.787,
        f"Frame {t}",
        fontsize=11.5,
        ha="center",
        color=navy,
        weight="bold",
    )
    for row, k in enumerate([1, -1]):
        z = curve(A[:, c], B[::k, c], V[:, c], W[::k, c], 60, (t - f) / 60)
        X, Y = np.rint(z.mean(0)).astype(int)
        bottom = 0.483 - 0.341 * row
        ax = fig.add_axes([left, bottom, 0.146, 0.284])
        ax.imshow(
            im[Y - 8 : Y + 9, X - 8 : X + 9],
            vmin=0,
            vmax=255,
            cmap="gray",
            extent=[X - 8.5, X + 8.5, Y + 8.5, Y - 8.5],
            interpolation="nearest",
        )
        for pt, marker, color in zip(z, ["o", "s"], ["#26e9da", "#ffac45"]):
            ax.plot(*pt, marker=marker, mec=color, ms=15, mfc="none", mew=1.55)
        ax.axis("off")
        values = im[tuple(np.rint(z).astype(int).T[::-1])]
        fig.text(
            left + 0.073,
            bottom - 0.032,
            f"{values[0]}   /   {values[1]}",
            fontsize=10.5,
            ha="center",
            color=navy,
        )
        if not col:
            fig.text(
                0.035,
                bottom + 0.13,
                ["Correct\npairing", "Swapped\npairing"][row],
                fontsize=12,
                weight="bold",
                color=navy,
            )
fig.text(
    0.035,
    0.024,
    "Each column repeats the same 17 × 17 pixels. Markers follow the two hypotheses. Numbers give raw intensities at the circle and square.",
    fontsize=9.7,
    color="#405b71",
)
fig.savefig(Path(__file__).with_name("Pair-112-172.png"), dpi=155)
