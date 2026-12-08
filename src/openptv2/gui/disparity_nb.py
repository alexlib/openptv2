"""Disparity viewer (marimo notebook): do the cameras agree on the particles they see?

Two views of one camera's particles in another camera (computations in `openptv2.rectify`):

* **each particle at its own depth**: every matched particle is triangulated from the other cameras (the reference
  camera left out, so it judges independently) and the blob of the second camera is moved to where that point appears
  in the reference camera. White: they agree. Red alone: a reference blob without a match. Red-cyan pairs: a match
  that misses (wrong match, merged blob, or calibration error);
* **one depth plane**: a pixel sees a whole line of points, so a whole image can only be moved through one assumed
  depth. Particles at that depth turn white; the others are displaced along the epipolar lines.

And, over many frames, how far each matched blob lies *across* the epipolar line of its partner (the error the band
has to absorb), with its pattern across the image.

Read only: nothing in the experiment is written.

Run as an app (widgets, no code):
    uv run --extra viz marimo run src/openptv2/gui/disparity_nb.py -- --yaml path/to/parameters_Run1.yaml

Edit (shows the code):
    uv run --extra viz marimo edit src/openptv2/gui/disparity_nb.py -- --yaml path/to/parameters_Run1.yaml
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Disparity viewer

    Do the cameras agree on the particles? The second camera's particles are shown in the reference camera:
    **red** = reference camera, **cyan** = the other camera's blobs moved into it, **white** = they coincide.
    """)


@app.cell
def _(mo):
    yaml_arg = mo.cli_args().get("yaml") or ""
    yaml_text = mo.ui.text(value=str(yaml_arg), label="parameter file", full_width=True)
    yaml_text
    return (yaml_text,)


@app.cell
def _(mo, yaml_text):
    import contextlib
    import io
    import warnings
    from pathlib import Path

    import numpy as np
    import yaml

    from openptv2.recorrespond import stored_frames
    from openptv2.vsc.heldout import load

    mo.stop(not yaml_text.value, mo.md("Give the experiment's parameter file above (or `-- --yaml <file>` on the command line)."))
    yaml_path = Path(yaml_text.value).expanduser().resolve()
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        setting = load(yaml_path)  # cameras, control and volume parameters, the run store (read only)
    cals, cpar, vpar, store = setting.cals, setting.cpar, setting.vpar, setting.store
    n_cams = len(cals)
    frames = stored_frames(store, n_cams)
    params = yaml.safe_load(yaml_path.read_text())
    z_range = (float(vpar.Zmin_lay[0]), float(vpar.Zmax_lay[0]))
    mo.md(f"{n_cams} cameras, {len(frames)} frames ({frames[0]} - {frames[-1]}), volume depth {z_range[0]:g} to {z_range[1]:g} mm.")
    return (
        Path,
        cals,
        cpar,
        frames,
        n_cams,
        np,
        params,
        store,
        vpar,
        yaml_path,
        z_range,
    )


@app.cell
def _(Path, np, params, yaml_path):
    from openptv2.pipeline.ptv import _frame_image_name, _read_gray_uint8, image_split

    def camera_images(frame: int, n_cams: int) -> list:
        """The images of one frame, one per camera (a splitter recording is cut into its views)."""
        ptv = params.get("ptv") or {}
        bases = [str(yaml_path.parent / b) for b in params["sequence"]["base_name"]]
        if ptv.get("splitter"):
            whole = _read_gray_uint8(_frame_image_name(bases[0], frame))
            views = image_split(whole, order=ptv.get("splitter_order") or [0, 1, 3, 2])
            return [np.asarray(v, float) for v in views[:n_cams]]
        return [np.asarray(_read_gray_uint8(Path(_frame_image_name(bases[c], frame))), float) for c in range(n_cams)]

    return (camera_images,)


@app.cell
def _(frames, mo, n_cams, z_range):
    frame_ui = mo.ui.slider(steps=frames, value=frames[len(frames) // 2], label="frame", show_value=True)
    cams = [f"camera {c + 1}" for c in range(n_cams)]
    ref_ui = mo.ui.dropdown(cams, value=cams[0], label="reference (red)")
    other_ui = mo.ui.dropdown(cams, value=cams[1], label="other (cyan)")
    mode_ui = mo.ui.radio(["each particle at its own depth", "one depth plane"], value="each particle at its own depth",
                          label="view")
    z_ui = mo.ui.slider(z_range[0], z_range[1], step=0.25, value=0.5 * (z_range[0] + z_range[1]),
                        label="depth plane z [mm]", show_value=True)
    gain_ui = mo.ui.slider(0.5, 4.0, step=0.1, value=1.6, label="brightness", show_value=True)
    zoom_ui = mo.ui.dropdown(["whole image", "1/2", "1/4", "1/8"], value="whole image", label="zoom")
    cx_ui = mo.ui.slider(0.0, 1.0, step=0.01, value=0.5, label="zoom centre x", show_value=True)
    cy_ui = mo.ui.slider(0.0, 1.0, step=0.01, value=0.5, label="zoom centre y", show_value=True)
    rings_ui = mo.ui.checkbox(value=True, label="rings: matched particles within 0.5 mm of the plane")
    mo.vstack([mo.hstack([frame_ui, ref_ui, other_ui, mode_ui], justify="start"),
               mo.hstack([z_ui, rings_ui, gain_ui], justify="start"),
               mo.hstack([zoom_ui, cx_ui, cy_ui], justify="start")])
    return (
        cx_ui,
        cy_ui,
        frame_ui,
        gain_ui,
        mode_ui,
        other_ui,
        ref_ui,
        rings_ui,
        z_ui,
        zoom_ui,
    )


@app.cell
def _(camera_images, frame_ui, n_cams, np, store):
    # the frame: images, matched particles (blob positions per camera, NaN where not seen) and their 3D positions
    frame = frame_ui.value
    images = camera_images(frame, n_cams)
    pos, ids = store.read_correspondences(frame)
    ids = np.asarray(ids)[:, :n_cams]  # the store pads the camera columns
    targets = [np.asarray(store.root[f"targets/cam_{c}/frame_{frame:06d}"]) for c in range(n_cams)]
    obs = np.full((len(ids), n_cams, 2), np.nan)
    for c in range(n_cams):
        seen = ids[:, c] >= 0
        obs[seen, c] = targets[c][ids[seen, c], 1:3]
    return frame, images, obs, pos


@app.cell
def _(cals, cpar, images, mo, mode_ui, np, obs, other_ui, ref_ui, vpar, z_ui):
    from openptv2 import rectify

    a = int(ref_ui.value.split()[-1]) - 1
    b = int(other_ui.value.split()[-1]) - 1
    mo.stop(a == b, mo.md("Choose two different cameras."))
    if mode_ui.value == "each particle at its own depth":
        # matches seen by both cameras and by enough others to be triangulated without the reference camera
        use = np.isfinite(obs[:, a, 0]) & np.isfinite(obs[:, b, 0]) & (np.isfinite(obs[..., 0]).sum(axis=1) >= 3)
        predicted = rectify.predict(obs[use], cals, cpar, vpar, leave_out=a)  # where camera a should see them
        moved = rectify.transfer(images[b], obs[use, b], predicted, images[a].shape)  # camera b's blobs moved there
        miss = np.linalg.norm(predicted - obs[use, a], axis=1)
    else:
        moved = rectify.mapped_image(images[b], cals[a], cals[b], cpar, z_ui.value)  # through the plane z
        use, miss = None, None
    return a, b, miss, moved, rectify


@app.cell
def _(
    a,
    b,
    cx_ui,
    cy_ui,
    frame,
    gain_ui,
    images,
    miss,
    mode_ui,
    moved,
    np,
    obs,
    pos,
    rectify,
    rings_ui,
    z_ui,
    zoom_ui,
):
    import matplotlib.pyplot as plt

    rgb = rectify.overlay(images[a], moved, gain=gain_ui.value)
    fig, ax = plt.subplots(figsize=(8, 8 * rgb.shape[0] / rgb.shape[1]))
    ax.imshow(rgb, interpolation="nearest")
    if mode_ui.value == "one depth plane" and rings_ui.value:
        near = np.isfinite(obs[:, a, 0]) & (np.abs(pos[:, 2] - z_ui.value) < 0.5)
        ax.scatter(obs[near, a, 0] - 0.5, obs[near, a, 1] - 0.5, s=120, facecolors="none", edgecolors="#f2c200", lw=1)
    fraction = {"whole image": 1.0, "1/2": 0.5, "1/4": 0.25, "1/8": 0.125}[zoom_ui.value]
    rows, cols = rgb.shape[:2]
    w, h = cols * fraction, rows * fraction
    x0 = np.clip(cx_ui.value * cols - w / 2, 0, cols - w)
    y0 = np.clip(cy_ui.value * rows - h / 2, 0, rows - h)
    ax.set_xlim(x0, x0 + w)
    ax.set_ylim(y0 + h, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    what = ("each matched particle moved at its own depth (triangulated without the red camera)"
            if mode_ui.value == "each particle at its own depth" else f"through the plane z = {z_ui.value:+.2f} mm")
    ax.set_title(f"frame {frame}: camera {a + 1} (red), camera {b + 1} (cyan) {what}", fontsize=9)
    fig.tight_layout()
    summary = ""
    if miss is not None and len(miss):
        summary = (f"**{len(miss)} matched particles**: the predicted position is a median **{np.median(miss):.3f} px** from "
                   f"the camera {a + 1} blob; {100 * np.mean(miss < 0.3):.0f} % within 0.3 px, "
                   f"{100 * np.mean(miss > 1):.0f} % further than 1 px.")
    plt.close(fig)
    (fig, summary)
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The error across the epipolar lines, over many frames

    For every match: how far the reference camera's blob lies **across** the epipolar line of its partner. Along the
    line is depth; across is what the calibration and the detection get wrong. Arrows: the mean per cell, magnified.
    """)


@app.cell
def _(frames, mo):
    many_ui = mo.ui.slider(1, len(frames), step=1, value=min(50, len(frames)), label="frames", show_value=True)
    cell_ui = mo.ui.slider(8, 64, step=8, value=16, label="cell [px]", show_value=True)
    scale_ui = mo.ui.slider(10, 500, step=10, value=150, label="arrow magnification", show_value=True)
    go_ui = mo.ui.run_button(label="compute")
    mo.hstack([many_ui, cell_ui, scale_ui, go_ui], justify="start")
    return cell_ui, go_ui, many_ui, scale_ui


@app.cell
def _(
    a,
    b,
    cals,
    cpar,
    frames,
    go_ui,
    many_ui,
    mo,
    n_cams,
    np,
    rectify,
    store,
    z_range,
):
    mo.stop(not go_ui.value, mo.md("Press **compute** (it reads the chosen number of frames)."))
    chosen = frames[:: max(1, len(frames) // many_ui.value)][: many_ui.value]
    px_list, across_list, signed_list = [], [], []
    for f in chosen:
        _, ids_f = store.read_correspondences(f)
        ids_f = np.asarray(ids_f)[:, :n_cams]
        m = (ids_f[:, a] >= 0) & (ids_f[:, b] >= 0)
        pa = np.asarray(store.root[f"targets/cam_{a}/frame_{f:06d}"])[ids_f[m, a], 1:3]
        pb = np.asarray(store.root[f"targets/cam_{b}/frame_{f:06d}"])[ids_f[m, b], 1:3]
        across, signed, _, _ = rectify.epipolar_offsets(pa, pb, cals[a], cals[b], cpar, z_range)
        px_list.append(pa)
        across_list.append(across)
        signed_list.append(signed)
    px_a, across_a, signed_a = np.concatenate(px_list), np.concatenate(across_list), np.concatenate(signed_list)
    return across_a, chosen, px_a, signed_a


@app.cell
def _(
    a,
    across_a,
    b,
    cell_ui,
    chosen,
    images,
    np,
    plt,
    px_a,
    scale_ui,
    signed_a,
):
    inside = np.abs(signed_a) < 1.0  # matched within a sensible band (points added by tracking can be far off)
    size = cell_ui.value
    key = (px_a[inside, 0] // size).astype(int) * 10000 + (px_a[inside, 1] // size).astype(int)
    uniq, inv = np.unique(key, return_inverse=True)
    count = np.bincount(inv)
    mean = np.stack([np.bincount(inv, weights=across_a[inside, j]) for j in range(2)], 1) / count[:, None]
    centre = np.stack([np.bincount(inv, weights=px_a[inside, j]) for j in range(2)], 1) / count[:, None]
    enough = count >= 10
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax1.imshow(images[a], cmap="gray", alpha=0.45)
    k = scale_ui.value
    ax1.quiver(centre[enough, 0] - 0.5, centre[enough, 1] - 0.5, k * mean[enough, 0], k * mean[enough, 1], angles="xy",
               scale_units="xy", scale=1, color="#e0442b", width=0.004)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title(f"camera {a + 1} against the epipolar lines of camera {b + 1}: mean offset across the line per "
                  f"{size} px cell (x {k:g}), {len(chosen)} frames", fontsize=9)
    s = signed_a[inside]
    ax2.hist(s, bins=120, range=(-0.6, 0.6), color="#257de0")
    ax2.set_yticks([])
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.set_xlabel("offset across the epipolar line [px]")
    ax2.set_title(f"{inside.sum()} matches: median |offset| {np.median(np.abs(s)):.3f} px, mean {np.mean(s):+.3f} px, "
                  f"95 % within {np.percentile(np.abs(s), 95):.2f} px", fontsize=9)
    fig2.tight_layout()
    plt.close(fig2)
    fig2


if __name__ == "__main__":
    app.run()
