"""Disparity viewer (marimo notebook): do the cameras agree on what they see?

Two sources:

* **a recording**: the matched particles of a frame (from the run store);
* **the calibration images**: the target's dots, numbered as the calibration numbers them (``sortgrid`` with the
  parameter file's ``sortgrid.radius``, dots detected with its ``detect_plate`` settings). This checks that every dot is
  identified correctly: a dot given the wrong number lands a whole dot spacing away from where the other cameras, or the
  target's known coordinates, put it.

Two views of one camera's blobs in another camera (computations in `openptv2.rectify`):

* **each point at its own depth**: every point is placed in 3D from the *other* cameras (the reference camera left out,
  so it judges independently) or, for calibration dots, from the target's known coordinates; the second camera's blob is
  moved to where that point appears in the reference camera. White: they agree. Red alone: a reference blob without a
  match or number. Red-cyan pairs: a point that misses (a wrong match or number, a merged blob, or a calibration error);
* **one depth plane**: a pixel sees a whole line of points, so a whole image can only be moved through one assumed
  depth. Points at that depth turn white; the others are displaced along the epipolar lines.

And how far each matched blob lies *across* the epipolar line of its partner, with its pattern across the image.

Read only: nothing in the experiment is written.

Run as an app (widgets, no code):
    uv run --extra viz marimo run src/openptv2/gui/disparity_nb.py -- --yaml path/to/parameters_Run1.yaml [--source calibration]

Optional starting view: ``--ref 1 --other 3 --zoom 1/4 --cx 0.6 --cy 0.33`` (cameras counted from 1; zoom centre as a
fraction of the image width and height).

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

    Do the cameras agree on what they see? The second camera's blobs are shown in the reference camera:
    **red** = reference camera, **cyan** = the other camera's blobs moved into it, **white** = they coincide.
    """)
    return


@app.cell
def _(mo):
    args = mo.cli_args()
    yaml_text = mo.ui.text(value=str(args.get("yaml") or ""), label="parameter file", full_width=True)
    source_arg = str(args.get("source") or "")
    start = {k: str(args.get(k)) for k in ("ref", "other", "zoom", "cx", "cy") if args.get(k) is not None}
    yaml_text
    return source_arg, start, yaml_text


@app.cell
def _(mo, yaml_text):
    import contextlib
    import io
    import warnings
    from pathlib import Path

    import numpy as np
    import yaml

    from openptv2.recorrespond import load_parameters, stored_frames
    from openptv2.storage import RunStore
    from openptv2.storage.run_store import find_existing_store

    mo.stop(not yaml_text.value, mo.md("Give the experiment's parameter file above (or `-- --yaml <file>` on the command line)."))
    yaml_path = Path(yaml_text.value).expanduser().resolve()
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, vpar, cals, _ = load_parameters(yaml_path)  # cameras, control and volume parameters
    n_cams = len(cals)
    params = yaml.safe_load(yaml_path.read_text())
    z_range = (float(vpar.Zmin_lay[0]), float(vpar.Zmax_lay[0]))
    found = find_existing_store(str(yaml_path)) or find_existing_store(str(yaml_path.parent))
    store = RunStore(found, mode="r") if found else None  # the recording, read only
    frames = stored_frames(store, n_cams) if store is not None else []
    have = f"{len(frames)} recorded frames ({frames[0]} - {frames[-1]})" if frames else "no recorded frames"
    mo.md(f"{n_cams} cameras, {have}, volume depth {z_range[0]:g} to {z_range[1]:g} mm.")
    return Path, cals, contextlib, cpar, frames, io, n_cams, np, params, store, vpar, yaml_path, z_range


@app.cell
def _(Path, np, params, yaml_path):
    from openptv2.pipeline.ptv import _frame_image_name, _read_gray_uint8, image_split

    def camera_images(frame: int, n_cams: int) -> list:
        """The images of one recorded frame, one per camera (a splitter recording is cut into its views)."""
        ptv = params.get("ptv") or {}
        bases = [str(yaml_path.parent / b) for b in params["sequence"]["base_name"]]
        if ptv.get("splitter"):
            whole = _read_gray_uint8(_frame_image_name(bases[0], frame))
            views = image_split(whole, order=ptv.get("splitter_order") or [0, 1, 3, 2])
            return [np.asarray(v, float) for v in views[:n_cams]]
        return [np.asarray(_read_gray_uint8(Path(_frame_image_name(bases[c], frame))), float) for c in range(n_cams)]

    def calibration_images(n_cams: int, cpar) -> list:
        """The calibration image of every camera (a multiplexed frame is cut into its views)."""
        from imageio.v3 import imread
        from skimage.color import rgb2gray

        from openptv2.autocalibration import _cam_view, cam_files

        out = []
        for c in range(n_cams):
            raw = imread(cam_files(yaml_path.parent, c)[0])
            if raw.shape[:2] != (cpar.imy, cpar.imx):
                raw = _cam_view(yaml_path.parent, c, raw)
            if raw.ndim == 3:
                raw = 255 * rgb2gray(raw)
            out.append(np.asarray(raw, float))
        return out

    return calibration_images, camera_images


@app.cell
def _(frames, mo, n_cams, source_arg, start, z_range):
    sources = (["recording"] if frames else []) + ["calibration images"]
    source_ui = mo.ui.radio(sources, value="calibration images" if source_arg.startswith("cal") or not frames else "recording",
                            label="source")
    frame_ui = mo.ui.slider(steps=frames or [0], value=frames[len(frames) // 2] if frames else 0, label="frame",
                            show_value=True)
    cams = [f"camera {c + 1}" for c in range(n_cams)]
    ref_ui = mo.ui.dropdown(cams, value=f"camera {start.get('ref', 1)}", label="reference (red)")
    other_ui = mo.ui.dropdown(cams, value=f"camera {start.get('other', 2)}", label="other (cyan)")
    mode_ui = mo.ui.radio(["each point at its own depth", "one depth plane"], value="each point at its own depth", label="view")
    origin_ui = mo.ui.radio(["the other cameras", "the target's known coordinates"], value="the other cameras",
                            label="3D position from (calibration dots)")
    z_ui = mo.ui.slider(z_range[0], z_range[1], step=0.25, value=0.5 * (z_range[0] + z_range[1]),
                        label="depth plane z [mm]", show_value=True)
    gain_ui = mo.ui.slider(0.5, 4.0, step=0.1, value=1.6, label="brightness", show_value=True)
    zoom_ui = mo.ui.dropdown(["whole image", "1/2", "1/4", "1/8"], value=start.get("zoom", "whole image"), label="zoom")
    cx_ui = mo.ui.slider(0.0, 1.0, step=0.01, value=float(start.get("cx", 0.5)), label="zoom centre x", show_value=True)
    cy_ui = mo.ui.slider(0.0, 1.0, step=0.01, value=float(start.get("cy", 0.5)), label="zoom centre y", show_value=True)
    rings_ui = mo.ui.checkbox(value=True, label="rings: points within 0.5 mm of the plane")
    labels_ui = mo.ui.checkbox(value=True, label="dot numbers")
    mo.vstack([mo.hstack([source_ui, frame_ui, ref_ui, other_ui], justify="start"),
               mo.hstack([mode_ui, origin_ui, labels_ui], justify="start"),
               mo.hstack([z_ui, rings_ui, gain_ui], justify="start"),
               mo.hstack([zoom_ui, cx_ui, cy_ui], justify="start")])
    return cx_ui, cy_ui, frame_ui, gain_ui, labels_ui, mode_ui, origin_ui, other_ui, ref_ui, rings_ui, source_ui, z_ui, zoom_ui


@app.cell
def _(cals, contextlib, cpar, io, n_cams, params, yaml_path):
    from openptv2.config.parameter_models import sortgrid_radius
    from openptv2.selfcal import numbered_dots

    # the calibration target's dots, numbered as the calibration numbers them (read once)
    with contextlib.redirect_stdout(io.StringIO()):
        radius = float(sortgrid_radius(params))
        dot_numbers, dot_xyz, dot_obs, dot_detected = numbered_dots(yaml_path.parent, cals, cpar, radius)
    return dot_detected, dot_numbers, dot_obs, dot_xyz, radius


@app.cell
def _(calibration_images, camera_images, cpar, dot_numbers, dot_obs, dot_xyz, frame_ui, n_cams, np, source_ui, store):
    # what is looked at: images, points (blob position per camera, NaN where not _seen), their 3D positions and labels
    if source_ui.value == "calibration images":
        images = calibration_images(n_cams, cpar)
        obs, pos, labels = dot_obs, dot_xyz, dot_numbers
        title = "calibration images"
    else:
        frame = frame_ui.value
        images = camera_images(frame, n_cams)
        pos, ids = store.read_correspondences(frame)
        ids = np.asarray(ids)[:, :n_cams]  # the store pads the camera columns
        targets = [np.asarray(store.root[f"targets/cam_{c}/frame_{frame:06d}"]) for c in range(n_cams)]
        obs = np.full((len(ids), n_cams, 2), np.nan)
        for _c in range(n_cams):
            _seen = ids[:, _c] >= 0
            obs[_seen, _c] = targets[_c][ids[_seen, _c], 1:3]
        labels = None
        title = f"frame {frame}"
    return images, labels, obs, pos, title


@app.cell
def _(cals, cpar, images, mo, mode_ui, np, obs, origin_ui, other_ui, pos, ref_ui, source_ui, vpar, z_ui):
    from openptv2 import rectify
    from openptv2.loco import project_pixels

    a = int(ref_ui.value.split()[-1]) - 1
    b = int(other_ui.value.split()[-1]) - 1
    mo.stop(a == b, mo.md("Choose two different cameras."))
    known = source_ui.value == "calibration images" and origin_ui.value == "the target's known coordinates"
    if mode_ui.value == "each point at its own depth":
        if known:  # where the target's known 3D coordinates appear in camera a
            use = np.isfinite(obs[:, a, 0]) & np.isfinite(obs[:, b, 0])
            predicted = project_pixels(pos[use], cals[a], cpar)
        else:  # points seen by both cameras and by enough others to be placed in 3D without camera a
            use = np.isfinite(obs[:, a, 0]) & np.isfinite(obs[:, b, 0]) & (np.isfinite(obs[..., 0]).sum(axis=1) >= 3)
            predicted = rectify.predict(obs[use], cals, cpar, vpar, leave_out=a)
        moved = rectify.transfer(images[b], obs[use, b], predicted, images[a].shape, radius=6.0 if known or
                                 source_ui.value == "calibration images" else 3.0)  # camera b's blobs moved there
        miss = np.linalg.norm(predicted - obs[use, a], axis=1)
    else:
        moved = rectify.mapped_image(images[b], cals[a], cals[b], cpar, z_ui.value)  # through the plane z
        use, miss, predicted = None, None, None
    return a, b, known, miss, moved, predicted, rectify, use


@app.cell
def _(a, b, cx_ui, cy_ui, gain_ui, images, known, labels, labels_ui, miss, mo, mode_ui, moved, np, obs, pos, rectify,
      rings_ui, title, use, z_ui, zoom_ui):
    import matplotlib.pyplot as plt

    rgb = rectify.overlay(images[a], moved, gain=gain_ui.value)
    fig, ax = plt.subplots(figsize=(9, 9 * rgb.shape[0] / rgb.shape[1]))
    ax.imshow(rgb, interpolation="nearest")
    if mode_ui.value == "one depth plane" and rings_ui.value:
        near = np.isfinite(obs[:, a, 0]) & (np.abs(pos[:, 2] - z_ui.value) < 0.5)
        ax.scatter(obs[near, a, 0] - 0.5, obs[near, a, 1] - 0.5, s=160, facecolors="none", edgecolors="#f2c200", lw=1)
    fraction = {"whole image": 1.0, "1/2": 0.5, "1/4": 0.25, "1/8": 0.125}[zoom_ui.value]
    rows, cols = rgb.shape[:2]
    w, h = cols * fraction, rows * fraction
    x0 = np.clip(cx_ui.value * cols - w / 2, 0, cols - w)
    y0 = np.clip(cy_ui.value * rows - h / 2, 0, rows - h)
    if labels is not None and labels_ui.value:
        _seen = np.isfinite(obs[:, a, 0])
        for n_, (x, y) in zip(labels[_seen], obs[_seen, a]):
            if x0 <= x <= x0 + w and y0 <= y <= y0 + h:
                ax.text(x + 6, y - 6, str(n_), color="#f2c200", fontsize=8)
    ax.set_xlim(x0, x0 + w)
    ax.set_ylim(y0 + h, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    if mode_ui.value == "each point at its own depth":
        _what = ("each point moved to its known target position" if known
                else "each point moved at its own depth (placed in 3D without the red camera)")
    else:
        _what = f"through the plane z = {z_ui.value:+.2f} mm"
    ax.set_title(f"{title}: camera {a + 1} (red), camera {b + 1} (cyan) {_what}", fontsize=9)
    fig.tight_layout()
    summary = ""
    if miss is not None and len(miss):
        worst = ""
        if labels is not None:
            order = np.argsort(miss)[::-1][:3]
            worst = "; largest: " + ", ".join(f"dot {labels[use][k]} {miss[k]:.1f} px" for k in order)
        summary = (f"**{len(miss)} points**: the predicted position is a median **{np.median(miss):.2f} px** from the "
                   f"camera {a + 1} blob; {100 * np.mean(miss < 0.3):.0f} % within 0.3 px, "
                   f"{100 * np.mean(miss > 1):.0f} % further than 1 px{worst}.")
    plt.close(fig)
    mo.vstack([fig, mo.md(summary)])
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Are all calibration dots identified correctly?

    For every numbered dot and camera: is the blob it was given the detected blob **nearest** to where the dot should be?
    Where it should be comes from the other cameras (dots seen by three cameras or more) and from the target's known
    coordinates (every dot). A dot with the wrong number is a whole dot spacing off and has another blob nearer.
    Dots that **share a blob** are hidden behind one another (or merged): the blob's centre is an average over dots at
    different depths, and they should not be used for the calibration.
    """)
    return


@app.cell
def _(cals, cpar, dot_detected, dot_numbers, dot_obs, dot_xyz, mo, n_cams, np, radius, rectify, vpar):
    from scipy.spatial import cKDTree

    from openptv2.loco import project_pixels as _project

    rows_ = []
    flagged = []
    shared_list = []
    for _c in range(n_cams):
        numbered = np.isfinite(dot_obs[:, _c, 0])
        _, inverse, counts = np.unique(np.round(dot_obs[numbered, _c], 3), axis=0, return_inverse=True, return_counts=True)
        sharing = dot_numbers[numbered][counts[inverse.ravel()] > 1]
        if len(sharing):
            shared_list.append(f"camera {_c + 1}: dots {', '.join(map(str, sharing))}")
        tree = cKDTree(dot_detected[_c]) if len(dot_detected[_c]) else None
        result = {}
        for name, use_, where in (
            ("other cameras", numbered & (np.isfinite(dot_obs[..., 0]).sum(axis=1) >= 3), None),
            ("known coordinates", numbered, "known"),
        ):
            if not use_.any() or tree is None:
                result[name] = (0, 0, float("nan"), 0.0)
                continue
            target = (_project(dot_xyz[use_], cals[_c], cpar) if where else
                      rectify.predict(dot_obs[use_], cals, cpar, vpar, leave_out=_c))
            dist, idx = tree.query(target, k=2)
            nearest_is_assigned = np.linalg.norm(dot_detected[_c][idx[:, 0]] - dot_obs[use_, _c], axis=1) < 0.01
            miss_ = np.linalg.norm(target - dot_obs[use_, _c], axis=1)
            for _k in np.flatnonzero(~nearest_is_assigned):
                flagged.append(f"camera {_c + 1}, dot {dot_numbers[use_][_k]} ({name}): the dot is {miss_[_k]:.1f} px from "
                               f"its blob, another blob is {dist[_k, 0]:.1f} px from it")
            result[name] = (int(use_.sum()), int(nearest_is_assigned.sum()), float(np.median(miss_)), float(np.max(miss_)))
        oc, kc = result["other cameras"], result["known coordinates"]
        rows_.append({"camera": _c + 1, "blobs detected": len(dot_detected[_c]), "dots numbered": int(numbered.sum()),
                      "dots sharing a blob": len(sharing),
                      "checked by the other cameras": oc[0], "nearest = assigned (cameras)": oc[1],
                      "median miss (cameras) px": round(oc[2], 2), "largest miss (cameras) px": round(oc[3], 2),
                      "checked by the coordinates": kc[0], "nearest = assigned (coordinates)": kc[1],
                      "median miss (coordinates) px": round(kc[2], 2)})
    verdict = ("**Every numbered dot is the blob nearest to where it should be, in every camera.**" if not flagged else
               "**Dots to look at** (zoom onto them above):\n\n" + "\n".join(f"- {f}" for f in flagged))
    if shared_list:
        verdict += ("\n\n**Dots sharing one blob** (hidden behind one another or merged; leave them out of the calibration):"
                    "\n\n" + "\n".join(f"- {s}" for s in shared_list))
    mo.vstack([mo.ui.table(rows_, selection=None), mo.md(f"{verdict}\n\nTarget: {len(dot_numbers)} dots; search radius "
                                                         f"{radius:g} px.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The error across the epipolar lines

    For every point seen by both cameras: how far the reference camera's blob lies **across** the epipolar line of its
    partner. Along the line is depth; across is what the calibration and the detection get wrong. Arrows: the mean
    per cell, magnified. For a recording, over many frames; for the calibration images, over the dots.
    """)
    return


@app.cell
def _(frames, mo):
    many_ui = mo.ui.slider(1, max(len(frames), 1), step=1, value=min(50, max(len(frames), 1)), label="frames (recording)",
                           show_value=True)
    cell_ui = mo.ui.slider(8, 128, step=8, value=16, label="cell [px]", show_value=True)
    scale_ui = mo.ui.slider(1, 500, step=1, value=150, label="arrow magnification", show_value=True)
    go_ui = mo.ui.run_button(label="compute")
    mo.hstack([many_ui, cell_ui, scale_ui, go_ui], justify="start")
    return cell_ui, go_ui, many_ui, scale_ui


@app.cell
def _(a, b, cals, cpar, frames, go_ui, many_ui, mo, n_cams, np, obs, rectify, source_ui, store, z_range):
    mo.stop(not go_ui.value, mo.md("Press **compute**."))
    if source_ui.value == "calibration images":
        both = np.isfinite(obs[:, a, 0]) & np.isfinite(obs[:, b, 0])
        pairs = [(obs[both, a], obs[both, b])]
        chosen = ["the calibration dots"]
    else:
        chosen = frames[:: max(1, len(frames) // many_ui.value)][: many_ui.value]
        pairs = []
        for f in chosen:
            _, ids_f = store.read_correspondences(f)
            ids_f = np.asarray(ids_f)[:, :n_cams]
            m = (ids_f[:, a] >= 0) & (ids_f[:, b] >= 0)
            pairs.append((np.asarray(store.root[f"targets/cam_{a}/frame_{f:06d}"])[ids_f[m, a], 1:3],
                          np.asarray(store.root[f"targets/cam_{b}/frame_{f:06d}"])[ids_f[m, b], 1:3]))
    px_list, across_list, signed_list = [], [], []
    for pa, pb in pairs:
        across, signed, _, _ = rectify.epipolar_offsets(pa, pb, cals[a], cals[b], cpar, z_range)
        px_list.append(pa)
        across_list.append(across)
        signed_list.append(signed)
    px_a, across_a, signed_a = np.concatenate(px_list), np.concatenate(across_list), np.concatenate(signed_list)
    return across_a, chosen, px_a, signed_a


@app.cell
def _(a, across_a, b, cell_ui, chosen, images, np, plt, px_a, scale_ui, signed_a, source_ui):
    limit = 30.0 if source_ui.value == "calibration images" else 1.0  # points added by tracking can be far off
    inside = np.abs(signed_a) < limit
    size = cell_ui.value
    key = (px_a[inside, 0] // size).astype(int) * 10000 + (px_a[inside, 1] // size).astype(int)
    _, inv = np.unique(key, return_inverse=True)
    count = np.bincount(inv)
    mean = np.stack([np.bincount(inv, weights=across_a[inside, j]) for j in range(2)], 1) / count[:, None]
    centre = np.stack([np.bincount(inv, weights=px_a[inside, j]) for j in range(2)], 1) / count[:, None]
    enough = count >= (1 if source_ui.value == "calibration images" else 10)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax1.imshow(images[a], cmap="gray", alpha=0.45)
    _k = scale_ui.value
    ax1.quiver(centre[enough, 0] - 0.5, centre[enough, 1] - 0.5, _k * mean[enough, 0], _k * mean[enough, 1], angles="xy",
               scale_units="xy", scale=1, color="#e0442b", width=0.004)
    ax1.set_xticks([])
    ax1.set_yticks([])
    _what = chosen[0] if source_ui.value == "calibration images" else f"{len(chosen)} frames"
    ax1.set_title(f"camera {a + 1} against the epipolar lines of camera {b + 1}: mean offset across the line per "
                  f"{size} px cell (x {_k:g}), {_what}", fontsize=9)
    s = signed_a[inside]
    span = max(0.6, float(np.percentile(np.abs(s), 99))) if len(s) else 0.6
    ax2.hist(s, bins=120 if source_ui.value != "calibration images" else 30, range=(-span, span), color="#257de0")
    ax2.set_yticks([])
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.set_xlabel("offset across the epipolar line [px]")
    ax2.set_title(f"{inside.sum()} points: median |offset| {np.median(np.abs(s)):.3f} px, mean {np.mean(s):+.3f} px, "
                  f"95 % within {np.percentile(np.abs(s), 95):.2f} px", fontsize=9)
    fig2.tight_layout()
    plt.close(fig2)
    fig2
    return


if __name__ == "__main__":
    app.run()
