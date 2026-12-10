"""Correlation band viewer (marimo notebook): do two cameras agree, seen from the images alone, no particle matching?

Camera B's images are mapped into camera A through a depth plane, and every small window of A is cross-correlated with
the same window of the mapped B, summed over frames (computations in `openptv2.vsc.imagecorr`). True particle pairs
draw a band through the correlation map along the epipolar line; its sideways offset is how far the cameras disagree
there. A right calibration puts every band through the centre.

Below: the offsets over camera A's image (arrows across the line), one window's summed correlation map and the profile
across its band, and the band for matching measured from the recorded blobs without matching
(`openptv2.vsc.autoband.band_from_candidates`). Plan and results:
docs/plans/2026-12-08-image-correlation-self-calibration.md.

Read only: nothing in the experiment is written.

Run as an app (widgets, no code):
    uv run --extra viz marimo run src/openptv2/gui/imagecorr_nb.py -- --yaml path/to/parameters_Run1.yaml

Add ``--run`` to compute at once, without pressing the buttons (then every change recomputes).

Edit (shows the code):
    uv run --extra viz marimo edit src/openptv2/gui/imagecorr_nb.py -- --yaml path/to/parameters_Run1.yaml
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
    # Correlation band viewer

    Camera B's images are mapped into camera A through a depth plane, and each small window of A is correlated with the
    same window of the mapped B, summed over many frames. Pairs of images of one particle draw a **band along the
    epipolar line**; wrong pairings spread at random. If the cameras agree, the band runs through the centre of the map;
    its **sideways offset** is the calibration error in that window. No particles are matched.
    """)
    return


@app.cell
def _(mo):
    args = mo.cli_args()
    yaml_text = mo.ui.text(value=str(args.get("yaml") or ""), label="parameter file", full_width=True)
    auto = args.get("run") is not None  # --run: compute without pressing the buttons (also for export)
    yaml_text
    return auto, yaml_text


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
    first, last = int(params["sequence"]["first"]), int(params["sequence"]["last"])
    found = find_existing_store(str(yaml_path)) or find_existing_store(str(yaml_path.parent))
    store = RunStore(found, mode="r") if found else None  # the recorded blobs, read only
    stored = stored_frames(store, n_cams) if store is not None else []
    pool = stored or list(range(first, last + 1))  # frames to correlate: the recorded ones (their images exist)
    mo.md(f"{n_cams} cameras, image frames {first} - {last}, volume depth {z_range[0]:g} to {z_range[1]:g} mm; "
          f"{len(stored)} frames of recorded blobs" + ("" if stored else " (no run store: the band section is skipped)") + ".")
    return Path, cals, cpar, n_cams, np, params, pool, store, stored, yaml_path, z_range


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
def _(mo, n_cams, pool, z_range):
    cams = [f"camera {c + 1}" for c in range(n_cams)]
    a_ui = mo.ui.dropdown(cams, value="camera 1", label="camera A")
    b_ui = mo.ui.dropdown(cams, value="camera 2", label="camera B (mapped)")
    z_ui = mo.ui.slider(z_range[0], z_range[1], step=0.25, value=0.5 * (z_range[0] + z_range[1]),
                        label="depth plane z [mm]", show_value=True)
    n_ui = mo.ui.slider(5, max(5, min(400, len(pool))), step=5, value=min(50, max(5, len(pool))),
                        label="frames (spread over the recording)", show_value=True)
    size_ui = mo.ui.dropdown(["32", "48", "64"], value="32", label="window [px]")
    go_ui = mo.ui.run_button(label="correlate")
    mo.vstack([mo.hstack([a_ui, b_ui, z_ui], justify="start"), mo.hstack([n_ui, size_ui, go_ui], justify="start")])
    return a_ui, b_ui, go_ui, n_ui, size_ui, z_ui


@app.cell
def _(a_ui, auto, b_ui, camera_images, cals, cpar, go_ui, mo, n_cams, n_ui, np, pool, size_ui, z_range, z_ui):
    from openptv2.vsc import imagecorr as ic

    mo.stop(not (go_ui.value or auto), mo.md("Choose the cameras and the plane, then press **correlate** (a few seconds per 10 frames)."))
    a = int(a_ui.value.split()[-1]) - 1
    b = int(b_ui.value.split()[-1]) - 1
    mo.stop(a == b, mo.md("Choose two different cameras."))
    frames = [pool[i] for i in sorted(set(np.linspace(0, len(pool) - 1, n_ui.value).round().astype(int).tolist()))]
    ims_a, ims_b = [], []
    with mo.status.progress_bar(total=len(frames), title="reading images") as _bar:
        for _f in frames:
            _ims = camera_images(_f, n_cams)
            ims_a.append(_ims[a])
            ims_b.append(_ims[b])
            _bar.update()
    size = int(size_ui.value)
    with mo.status.spinner(title="correlating"):
        bands = ic.measure(ims_a, ims_b, cals[a], cals[b], cpar, z_ui.value, z_range, size=size, step=size // 2)
    view = ims_a[0] - ic.background(ims_a)  # one frame of A, its steady background taken away
    return a, b, bands, frames, size, view


@app.cell
def _(mo):
    strength_ui = mo.ui.slider(3, 30, step=1, value=10, label="band strength at least", show_value=True)
    coverage_ui = mo.ui.slider(0.5, 1.0, step=0.05, value=0.9, label="window seen by B at least", show_value=True)
    scale_ui = mo.ui.slider(5, 500, step=5, value=50, label="arrow magnification", show_value=True)
    wx_ui = mo.ui.slider(0.0, 1.0, step=0.01, value=0.5, label="window: x", show_value=True)
    wy_ui = mo.ui.slider(0.0, 1.0, step=0.01, value=0.5, label="window: y", show_value=True)
    mo.vstack([mo.hstack([strength_ui, coverage_ui, scale_ui], justify="start"),
               mo.hstack([wx_ui, wy_ui], justify="start")])
    return coverage_ui, scale_ui, strength_ui, wx_ui, wy_ui


@app.cell
def _(bands, coverage_ui, np, strength_ui, view, wx_ui, wy_ui):
    good = np.isfinite(bands.offset) & (bands.strength >= strength_ui.value) & (bands.coverage >= coverage_ui.value)
    _target = np.array([wx_ui.value * view.shape[1], wy_ui.value * view.shape[0]])
    chosen_w = int(np.argmin(np.linalg.norm(bands.centres - _target, axis=1)))
    return chosen_w, good


@app.cell
def _(a, b, bands, chosen_w, frames, good, mo, np, scale_ui, size, view, z_ui):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    normal = np.column_stack([-bands.direction[:, 1], bands.direction[:, 0]])
    arrow = bands.offset[:, None] * normal  # A's blobs relative to their partners' lines, across the line
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax1.imshow(view, cmap="gray", vmax=np.percentile(view, 99.5))
    _k = scale_ui.value
    ax1.quiver(bands.centres[good, 0] - 0.5, bands.centres[good, 1] - 0.5, _k * arrow[good, 0], _k * arrow[good, 1],
               angles="xy", scale_units="xy", scale=1, color="#e0442b", width=0.004)
    weak = ~good & (bands.coverage > 0)
    ax1.scatter(bands.centres[weak, 0] - 0.5, bands.centres[weak, 1] - 0.5, s=4, color="#8a8a8a")
    _c = bands.centres[chosen_w]
    ax1.add_patch(Rectangle((_c[0] - size / 2 - 0.5, _c[1] - size / 2 - 0.5), size, size, fill=False, ec="#f2c200", lw=1.5))
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title(f"camera {a + 1} against camera {b + 1} through z = {z_ui.value:+.2f} mm, {len(frames)} frames\n"
                  f"red: band offset across the line (x {_k:g}); grey: no clear band", fontsize=9)
    off = bands.offset[good]
    if len(off):
        span = max(0.5, float(np.percentile(np.abs(off), 99)))
        ax2.hist(off, bins=60, range=(-span, span), color="#257de0")
        ax2.axvline(0, color="#444444", lw=0.8)
        ax2.set_title(f"{good.sum()} of {len(good)} windows with a clear band\nmedian {np.median(off):+.3f} px, "
                      f"median |offset| {np.median(np.abs(off)):.3f} px, 90 % within {np.percentile(np.abs(off), 90):.2f} px",
                      fontsize=9)
    ax2.set_yticks([])
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.set_xlabel("band offset across the epipolar line [px]")
    fig.tight_layout()
    plt.close(fig)
    mo.vstack([fig, mo.md("Arrows point the way camera A's particles lie from the epipolar lines of their partners in "
                          "camera B. A smooth pattern is a calibration error (a turn, a shift, a scale); arrows that "
                          "change at random from window to window are noise. The yellow square is the window shown "
                          "below.")])
    return (plt,)


@app.cell
def _(bands, chosen_w, good, mo, np, plt, size):
    _w = chosen_w
    _u = bands.direction[_w]
    _n = np.array([-_u[1], _u[0]])
    _c = bands.corr[_w]
    _half = min(size - 1, 12)
    _crop = _c[size - 1 - _half : size + _half, size - 1 - _half : size + _half]
    fig3, (bx1, bx2) = plt.subplots(1, 2, figsize=(11, 4.6))
    bx1.imshow(_crop, cmap="magma", extent=(-_half - 0.5, _half + 0.5, _half + 0.5, -_half - 0.5))
    _t = np.array([-_half, _half])
    bx1.plot(_t * _u[0], _t * _u[1], color="white", ls="--", lw=1, label="epipolar direction through the centre")
    if np.isfinite(bands.offset[_w]):
        # the peak sits on the side opposite to A's blobs: at -offset along the normal
        _o = -bands.offset[_w]
        bx1.plot(_t * _u[0] + _o * _n[0], _t * _u[1] + _o * _n[1], color="#2ee6d6", lw=1.2, label="band found")
    bx1.set_xlim(-_half - 0.5, _half + 0.5)
    bx1.set_ylim(_half + 0.5, -_half - 0.5)
    bx1.set_xlabel("shift x [px]")
    bx1.set_ylabel("shift y [px]")
    bx1.legend(fontsize=7, loc="lower left", framealpha=0.6)
    _x, _y = bands.centres[_w]
    bx1.set_title(f"summed correlation, window at x {_x:.0f}, y {_y:.0f}", fontsize=9)
    bx2.plot(-bands.shifts, bands.profile[_w], color="#257de0", lw=1.5)
    bx2.axvline(0, color="#444444", lw=0.8)
    if np.isfinite(bands.offset[_w]):
        bx2.axvline(bands.offset[_w], color="#e0442b", lw=1.2)
    bx2.set_xlabel("offset across the epipolar line [px] (sign as the arrows)")
    bx2.set_yticks([])
    bx2.spines[["top", "right", "left"]].set_visible(False)
    _state = "used" if good[_w] else "not used (weak band or window partly outside camera B)"
    bx2.set_title(f"profile across the band: offset {bands.offset[_w]:+.3f} px, strength {bands.strength[_w]:.0f},\n"
                  f"seen by B {100 * bands.coverage[_w]:.0f} %, {_state}", fontsize=9)
    fig3.tight_layout()
    plt.close(fig3)
    fig3
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The band for matching, from the recorded blobs (no matching)

    Every blob of camera A against the epipolar line of **every** blob of camera B, summed over the frames. Wrong
    candidates spread evenly across the line; the true partners pile up in a peak. The peak's **centre** is the
    calibration error left for the pair (it should agree with the median offset above); its **sharp width** is the
    position noise of single blobs. The band for matching is the largest centre over the camera pairs plus
    6 × the median sharp width (`vsc.autoband.band_from_candidates`).
    """)
    return


@app.cell
def _(mo):
    band_go_ui = mo.ui.run_button(label="measure the band (all camera pairs)")
    band_go_ui
    return (band_go_ui,)


@app.cell
def _(a, auto, b, band_go_ui, cals, cpar, mo, n_cams, np, plt, store, stored, band_frames, z_range):
    from openptv2.vsc.autoband import (
        SHARP_FACTOR,
        SINGLE_FACTOR,
        band_from_candidates,
        candidate_distances,
        candidate_peak,
    )

    mo.stop(store is None or not stored, mo.md("No recorded blobs for this experiment."))
    mo.stop(not (band_go_ui.value or auto), mo.md("Press **measure the band**."))
    use = stored[:: max(1, len(stored) // band_frames)][:band_frames]
    blobs = [[np.asarray(store.root[f"targets/cam_{c}/frame_{f:06d}"])[:, 1:3] for c in range(n_cams)] for f in use]
    with mo.status.spinner(title="measuring"):
        band, peaks = band_from_candidates(blobs, cals, cpar, z_range)
        d = np.concatenate([candidate_distances(fr[a], fr[b], cals[a], cals[b], cpar, z_range) for fr in blobs])
    fig4, cx = plt.subplots(figsize=(9, 3.6))
    cx.hist(d, bins=np.arange(-4, 4.001, 0.05), color="#257de0")
    p = peaks[(a, b)] if a < b else candidate_peak(d)  # the pair's peak, A's blobs against B's lines
    centre = p.centre
    cx.axvline(centre, color="#e0442b", lw=1.2)
    _f = SHARP_FACTOR if any(q.two_parts for q in peaks.values()) else SINGLE_FACTOR
    for _s in (-1, 1):
        cx.axvline(centre + _s * _f * p.sharp, color="#e0442b", lw=1.0, ls="--")
    cx.set_yticks([])
    cx.spines[["top", "right", "left"]].set_visible(False)
    cx.set_xlabel(f"distance of camera {a + 1}'s blobs from the epipolar lines of camera {b + 1}'s blobs [px]")
    _kind = "sharp width" if p.two_parts else "width (one hump, no sharp part)"
    cx.set_title(f"cameras {a + 1}-{b + 1}, {len(use)} frames: centre {centre:+.3f} px, {_kind} {p.sharp:.3f} px, "
                 f"peak / floor {p.contrast:.1f}\n(dashed: centre ± {_f:g} × width)", fontsize=9)
    fig4.tight_layout()
    plt.close(fig4)
    rows = [{"cameras": f"{i + 1}-{j + 1}", "centre px": round(q.centre, 3), "sharp part": "yes" if q.two_parts else "no",
             "width px": round(q.sharp, 3), "broad width px": round(q.broad, 2), "peak / floor": round(q.contrast, 1)}
            for (i, j), q in peaks.items()]
    mo.vstack([fig4, mo.ui.table(rows, selection=None),
               mo.md(f"**Band for matching: {band:.2f} px** (largest centre {max(abs(q.centre) for q in peaks.values()):.3f} px "
                     f"+ {_f:g} × the median width{'' if _f == SHARP_FACTOR else ', no sharp part in any pair'}). "
                     f"A centre far from zero means the cameras disagree: correct them first, then measure again. "
                     f"The factor {SHARP_FACTOR:g} (sharp part) was chosen against a synthetic truth; {SINGLE_FACTOR:g} "
                     f"(one hump, as on real images so far) is not checked: compare with the band in use.")])
    return


@app.cell
def _():
    band_frames = 10  # frames of blobs for the band: enough for a clear peak, a few seconds
    return (band_frames,)


if __name__ == "__main__":
    app.run()
