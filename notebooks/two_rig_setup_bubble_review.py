import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def imports():
    import contextlib
    import copy
    import io
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return Path, contextlib, copy, io, mo, np, plt


@app.cell(hide_code=True)
def intro(mo):
    mo.md(r"""
    # Two-rig setup: are the soap bubbles all found?

    One frame, one camera at a time, after the **median background** is subtracted. Three ways of finding the bubbles are drawn on the same zoomed piece of the image:

    - **standard**: openptv2's target recognition (grey threshold and blob size limits of `targ_rec`), with the YAML values or the ones set below;
    - **bubble detector**: `plugins.selected_detection: bubble` (local contrast in sigma, glints closer than the merge radius joined into one bubble);
    - **peaks**: every local brightness maximum above the threshold, a rough "what the eye counts" reference.

    The table counts all four cameras of the frame. Move the zoom with the sliders, or let it jump to the densest place or to a random bubble.
    """)


@app.cell
def rig_inputs(mo):
    _args = mo.cli_args()
    rig_yaml_1 = mo.ui.text(value=str(_args.get("rig1", "")), label="cameras 1-4: parameters YAML", full_width=True)
    rig_yaml_2 = mo.ui.text(value=str(_args.get("rig2", "")), label="cameras 5-8: parameters YAML", full_width=True)
    mo.vstack([mo.md("Start with `marimo edit <this notebook> -- --rig1 <rig 1 YAML> --rig2 <rig 2 YAML>`, "
                     "or paste the two paths here:"), rig_yaml_1, rig_yaml_2])
    return rig_yaml_1, rig_yaml_2


@app.cell
def rigs(Path, mo, rig_yaml_1, rig_yaml_2):
    mo.stop(not (rig_yaml_1.value and rig_yaml_2.value), mo.md("*Give the parameter YAML of both rigs above.*"))
    rigs = {
        "cameras 1-4": Path(rig_yaml_1.value).expanduser().resolve(),
        "cameras 5-8": Path(rig_yaml_2.value).expanduser().resolve(),
    }
    return (rigs,)


@app.cell
def load_rigs(contextlib, io, mo, rigs):
    from openptv2.background import build_backgrounds, read_background, recording_frames, subtract_background
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import py_start_proc_c


    def load_rig(yaml_path):
        """The rig's parameters and one median background per camera: the saved one (background/) when the
        run already made it, otherwise built here in memory (nothing is written to the data folder)."""
        pm = ParameterManager()
        with contextlib.redirect_stdout(io.StringIO()):
            pm.from_yaml(yaml_path)
            cpar, _spar, _vpar, _track, tpar, _cals, _epar = py_start_proc_c(pm)
        n = pm.num_cams
        saved = [yaml_path.parent / "background" / f"bg_cam{c + 1}.tif" for c in range(n)]
        if all(p.exists() for p in saved):
            backgrounds, source = [read_background(p) for p in saved], "saved in background/"
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                backgrounds, used = build_backgrounds(pm, log=lambda _m: None)
            source = f"built here from {len(used)} frames"
        bases = [b if b == "---" else str(yaml_path.parent / b) for b in pm.get_parameter("sequence")["base_name"]]
        return {"pm": pm, "yaml": yaml_path, "cpar": cpar, "tpar": tpar, "n": n, "bases": bases,
                "backgrounds": backgrounds, "source": source, "frames": recording_frames(pm)}


    with mo.status.spinner("Reading the rigs and their median backgrounds..."):
        rig_data = {name: load_rig(path) for name, path in rigs.items()}
    mo.md("  \n".join(f"**{name}**: background {r['source']}; recording frames {r['frames'][0]}..{r['frames'][-1]}"
                      for name, r in rig_data.items()))
    return rig_data, subtract_background


@app.cell(hide_code=True)
def pick_rig(mo, rigs):
    rig_pick = mo.ui.dropdown(list(rigs), value="cameras 1-4", label="rig")
    new_frame = mo.ui.button(label="random frame", value=0, on_click=lambda count: count + 1)
    return new_frame, rig_pick


@app.cell(hide_code=True)
def pick_frame(mo, new_frame, np, rig_data, rig_pick):
    _rig = rig_data[rig_pick.value]
    _frames = _rig["frames"]
    frame_in = mo.ui.number(start=int(_frames[0]), stop=int(_frames[-1]), label="frame",
                            value=int(np.random.default_rng(new_frame.value).choice(_frames)))
    first_cam = 1 if rig_pick.value.startswith("cameras 1") else 5
    camera_pick = mo.ui.dropdown({f"camera {first_cam + c}": c for c in range(_rig["n"])},
                                 value=f"camera {first_cam}", label="camera")
    return camera_pick, first_cam, frame_in


@app.cell(hide_code=True)
def settings(mo, rig_data, rig_pick):
    from openptv2.plugins.bubble_detection import BubbleParams

    _pm = rig_data[rig_pick.value]["pm"]
    _tr = _pm.get_parameter("targ_rec")
    _bp = BubbleParams(**(_pm.parameters.get("bubble_detection") or {}))
    grey = mo.ui.slider(1, 20, value=int(_tr["gvthres"][0]), label="grey threshold", show_value=True)
    nnmin = mo.ui.slider(1, 10, value=int(_tr["nnmin"]), label="smallest blob, pixels (nnmin)", show_value=True)
    nxymin = mo.ui.slider(1, 5, value=int(min(_tr["nxmin"], _tr["nymin"])), label="smallest width/height (nxmin, nymin)",
                          show_value=True)
    sumg = mo.ui.slider(0, 100, step=5, value=int(_tr["sumg_min"]), label="smallest grey sum (sumg_min)", show_value=True)
    z_thresh = mo.ui.slider(3.0, 12.0, step=0.5, value=float(_bp.z_thresh), label="contrast, local sigma (z_thresh)",
                            show_value=True)
    merge = mo.ui.slider(0, 8, value=int(_bp.merge_radius), label="glint merge radius, px", show_value=True)
    win = mo.ui.slider(9, 51, step=2, value=int(_bp.win), label="background window, px (win)", show_value=True)
    yaml_standard = {"grey": int(_tr["gvthres"][0]), "nnmin": int(_tr["nnmin"]),
                     "nxymin": int(min(_tr["nxmin"], _tr["nymin"])), "sumg": int(_tr["sumg_min"])}
    return grey, merge, nnmin, nxymin, sumg, win, yaml_standard, z_thresh


@app.cell(hide_code=True)
def zoom_controls(mo, rig_data, rig_pick):
    _bg0 = rig_data[rig_pick.value]["backgrounds"][0]
    zoom_size = mo.ui.dropdown({"64 px": 64, "128 px": 128, "256 px": 256, "512 px": 512}, value="128 px", label="zoom")
    zoom_to = mo.ui.radio(["a random bubble", "the densest place", "the sliders"], value="a random bubble", label="zoom to",
                          inline=True)
    another = mo.ui.button(label="another bubble", value=0, on_click=lambda count: count + 1)
    zoom_x = mo.ui.slider(0, _bg0.shape[1] - 1, value=_bg0.shape[1] // 2, label="x", show_value=True, full_width=True)
    zoom_y = mo.ui.slider(0, _bg0.shape[0] - 1, value=_bg0.shape[0] // 2, label="y", show_value=True, full_width=True)
    return another, zoom_size, zoom_to, zoom_x, zoom_y


@app.cell(hide_code=True)
def panel(
    another,
    camera_pick,
    frame_in,
    grey,
    merge,
    mo,
    new_frame,
    nnmin,
    nxymin,
    rig_pick,
    sumg,
    win,
    z_thresh,
    zoom_size,
    zoom_to,
    zoom_x,
    zoom_y,
):
    mo.vstack([
        mo.hstack([rig_pick, frame_in, new_frame, camera_pick], justify="start"),
        mo.hstack([
            mo.vstack([mo.md("**standard**"), grey, nnmin, nxymin, sumg]),
            mo.vstack([mo.md("**bubble detector**"), z_thresh, merge, win]),
            mo.vstack([mo.md("**zoom**"), zoom_size, zoom_to, another]),
        ], justify="start", gap=3),
        zoom_x, zoom_y,
    ])


@app.cell
def read_frame(
    contextlib,
    frame_in,
    io,
    mo,
    np,
    rig_data,
    rig_pick,
    subtract_background,
):
    from openptv2.pipeline.ptv import _ParamView, read_frame_images

    rig = rig_data[rig_pick.value]
    _view = _ParamView(ptv=rig["pm"].get_parameter("ptv") or {}, masking={})
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            originals = [np.asarray(im, np.uint8) for im in read_frame_images(_view, rig["bases"], rig["n"], frame_in.value)]
    except (OSError, ValueError) as _exc:
        mo.stop(True, mo.md(f"**Frame {frame_in.value} cannot be read** ({_exc}). Pick another frame."))
    subtracted = [subtract_background(im, bg) for im, bg in zip(originals, rig["backgrounds"], strict=True)]
    return originals, rig, subtracted


@app.cell
def detectors(contextlib, copy, io, np):
    from openptv2.algorithms.bubble_detection import detect_bubbles_fast
    from openptv2.segmentation import target_recognition
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree


    def standard(img, rig, cam, grey, nnmin, nxymin, sumg):
        """openptv2's target recognition with these limits; rows of x, y, pixels, grey sum."""
        tp = copy.deepcopy(rig["tpar"])
        g = list(tp.get_grey_thresholds())
        g[cam] = grey
        tp.set_grey_thresholds(g)
        tp.set_pixel_count_bounds((nnmin, tp.get_pixel_count_bounds()[1]))
        tp.set_xsize_bounds((nxymin, tp.get_xsize_bounds()[1]))
        tp.set_ysize_bounds((nxymin, tp.get_ysize_bounds()[1]))
        tp.set_min_sum_grey(sumg)
        with contextlib.redirect_stdout(io.StringIO()):
            found = target_recognition(img, tp, cam, rig["cpar"])
        return np.array([[t.x, t.y, t.n, t.sumg] for t in found], float).reshape(-1, 4)


    def bubble_detector(img, z_thresh, merge, win):
        """The bubble plugin's search (on the background-subtracted image, as the plugin gets it); rows of x, y, pixels."""
        xs, ys, npix = detect_bubbles_fast(img.astype(np.float64), win=win, z_thresh=z_thresh, merge_radius=merge,
                                           nnmin=1, nnmax=5000)
        return np.column_stack([xs, ys, npix]).reshape(-1, 3)


    def peaks(img, grey):
        """Every local maximum (3x3) at or above the threshold, flat tops counted once; rows of x, y."""
        top = (img >= grey) & (ndimage.maximum_filter(img, size=3) == img)
        labels, n = ndimage.label(top, structure=np.ones((3, 3)))
        if n == 0:
            return np.zeros((0, 2))
        yx = np.array(ndimage.center_of_mass(top, labels, range(1, n + 1)))
        return yx[:, ::-1]


    def groups(xy, radius):
        """How many groups the points form when points closer than ``radius`` are joined."""
        if len(xy) == 0 or radius <= 0:
            return len(xy)
        pairs = np.array(sorted(cKDTree(xy[:, :2]).query_pairs(radius)), int).reshape(-1, 2)
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy)))
        return connected_components(graph, directed=False)[0]

    return bubble_detector, cKDTree, groups, peaks, standard


@app.cell
def detect(
    bubble_detector,
    grey,
    merge,
    nnmin,
    nxymin,
    peaks,
    rig,
    standard,
    subtracted,
    sumg,
    win,
    yaml_standard,
    z_thresh,
):
    _set = {"grey": grey.value, "nnmin": nnmin.value, "nxymin": nxymin.value, "sumg": sumg.value}
    found = []
    for _c, _img in enumerate(subtracted):
        found.append({
            "yaml": standard(_img, rig, _c, **yaml_standard),
            "standard": standard(_img, rig, _c, **_set),
            "no limits": standard(_img, rig, _c, grey.value, 1, 1, 0),
            "bubble": bubble_detector(_img, z_thresh.value, merge.value, win.value),
            "peaks": peaks(_img, grey.value),
        })
    return (found,)


@app.cell(hide_code=True)
def counts(
    first_cam,
    found,
    frame_in,
    grey,
    groups,
    merge,
    mo,
    nnmin,
    rig_pick,
    sumg,
):
    _rows = []
    for _c, _f in enumerate(found):
        _free = _f["no limits"]
        _rows.append({
            "camera": first_cam + _c,
            "standard, YAML limits": len(_f["yaml"]),
            "standard, sliders": len(_f["standard"]),
            "standard, glints grouped": groups(_f["standard"], merge.value),
            "bubble detector": len(_f["bubble"]),
            "peaks": len(_f["peaks"]),
            "blobs above threshold": len(_free),
            f"of these < {nnmin.value} px": int((_free[:, 2] < nnmin.value).sum()),
            f"grey sum < {sumg.value}": int((_free[:, 3] < sumg.value).sum()),
        })
    mo.vstack([
        mo.md(f"**Frame {frame_in.value}, {rig_pick.value}: how many bubbles each way finds** (grouped = standard blobs "
              f"closer than the merge radius, {merge.value} px, counted once; the last three columns: standard detection "
              f"at threshold {grey.value} with no size or grey-sum limit, and how many of those the limits remove)"),
        mo.ui.table(_rows, selection=None, pagination=False),
    ])


@app.cell(hide_code=True)
def zoom_figure(
    another,
    cKDTree,
    camera_pick,
    first_cam,
    found,
    frame_in,
    grey,
    np,
    originals,
    plt,
    subtracted,
    zoom_size,
    zoom_to,
    zoom_x,
    zoom_y,
):
    from scipy.ndimage import uniform_filter

    _cam = camera_pick.value
    _raw, _sub, _f = originals[_cam], subtracted[_cam], found[_cam]
    _size = zoom_size.value
    if zoom_to.value == "the densest place":
        _dense = uniform_filter(_sub.astype(np.float32), _size)
        _cy, _cx = np.unravel_index(int(np.argmax(_dense)), _dense.shape)
    elif zoom_to.value == "a random bubble" and len(_f["standard"]):
        _cx, _cy = _f["standard"][np.random.default_rng(another.value).integers(len(_f["standard"])), :2]
    else:
        _cx, _cy = zoom_x.value, zoom_y.value
    _x0 = int(min(max(_cx - _size // 2, 0), _sub.shape[1] - _size))
    _y0 = int(min(max(_cy - _size // 2, 0), _sub.shape[0] - _size))
    _sl = (slice(_y0, _y0 + _size), slice(_x0, _x0 + _size))
    _top = max(float(np.percentile(_sub[_sl], 99.5)), grey.value + 1.0)


    def _inside(xy):
        keep = (xy[:, 0] >= _x0 - 0.5) & (xy[:, 0] < _x0 + _size - 0.5) & (xy[:, 1] >= _y0 - 0.5) & (xy[:, 1] < _y0 + _size - 0.5)
        return xy[keep]


    _fig, _axs = plt.subplots(2, 2, figsize=(14, 14))
    _ax = _axs[0, 0]
    _ax.imshow(_sub, cmap="gray", vmin=0, vmax=max(float(np.percentile(_sub, 99.9)), 1.0), interpolation="nearest")
    _ax.add_patch(plt.Rectangle((_x0, _y0), _size, _size, fill=False, color="red", lw=1.5))
    _ax.set_title(f"camera {first_cam + _cam}, frame {frame_in.value}: minus background; red box = zoom", fontsize=10)
    _ax = _axs[0, 1]
    _lo, _hi = np.percentile(_raw[_sl], [1, 99.5])
    _ax.imshow(_raw[_sl], cmap="gray", vmin=_lo, vmax=max(_hi, _lo + 1), interpolation="nearest",
               extent=(_x0 - 0.5, _x0 + _size - 0.5, _y0 + _size - 0.5, _y0 - 0.5))
    _ax.set_title(f"original, x {_x0}..{_x0 + _size}, y {_y0}..{_y0 + _size}", fontsize=10)
    _pk = _inside(_f["peaks"])
    _kept = _f["standard"]
    _free = _f["no limits"]
    if len(_kept) and len(_free):
        _near = cKDTree(_kept[:, :2]).query(_free[:, :2])[0] < 1.5
    else:
        _near = np.zeros(len(_free), bool)
    _dropped = _inside(_free[~_near])
    for _ax, _key, _colour, _name in ((_axs[1, 0], "standard", "red", "standard (sliders)"),
                                       (_axs[1, 1], "bubble", "cyan", "bubble detector")):
        _ax.imshow(_sub[_sl], cmap="gray", vmin=0, vmax=_top, interpolation="nearest",
                   extent=(_x0 - 0.5, _x0 + _size - 0.5, _y0 + _size - 0.5, _y0 - 0.5))
        _pts = _inside(_f[_key])
        _ax.scatter(_pts[:, 0], _pts[:, 1], s=260 * 64 / _size, facecolors="none", edgecolors=_colour, linewidths=1.4)
        _ax.scatter(_pk[:, 0], _pk[:, 1], s=14 * 64 / _size, c="yellow", marker="+", linewidths=1)
        if _key == "standard":
            _ax.scatter(_dropped[:, 0], _dropped[:, 1], s=260 * 64 / _size, facecolors="none", edgecolors="orange",
                        linewidths=1.4, linestyles="--")
        _extra = f"; dropped by the size / grey-sum limits: {len(_dropped)} (orange dashed)" if _key == "standard" else ""
        _ax.set_title(f"{_name}: {len(_pts)} in view (circles){_extra}\npeaks: {len(_pk)} (yellow +); grey 0..{_top:.0f}",
                      fontsize=10)
    for _ax in _axs.flat:
        _ax.set_xticks([])
        _ax.set_yticks([])
    _fig.tight_layout()
    _fig


@app.cell(hide_code=True)
def first_look(mo):
    mo.md(r"""
    ## What the first look showed (2026-12-12, rig 1-4, frame 2326, camera 1; YAML settings)

    - **Dense corner** (128 px around x 2230, y 1580): standard 70 bubbles, bubble detector 25. The bubble detector measures contrast against the *local* spread of the image, which the bubbles themselves raise: 3.4 grey there against 0.6 in an empty corner, so `z_thresh` 7 asks for about 24 grey in the dense corner and about 4 elsewhere. Lowering `z_thresh` to 4 finds 62 there but 14,846 over the frame (noise).
    - **Sparse middle** (256 px around x 900, y 1000): standard 36, and the YAML limits drop 69 more that are plainly bubbles in the original; the bubble detector finds 87.
    - **Whole frame**: 6,519 blobs above grey 4; the limits drop 2,695 of them (1,245 smaller than `nnmin` 3 px, 1,413 more with a grey sum under `sumg_min` 50). Typical dropped blob: 3 px, peak 5 grey, sum 21. `sumg_min` 50 was set for the image *before* the background was subtracted.
    """)


if __name__ == "__main__":
    app.run()
