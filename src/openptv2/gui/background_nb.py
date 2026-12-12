"""Median background viewer (marimo notebook): build a camera background from the run's own frames, compare what
detection finds with today's high-pass and after subtracting the background, and save it for the run.

The computation is in :mod:`openptv2.background` (tested); this notebook only shows it. See docs/recipes/background.md.

Run:
    uv run --extra viz marimo edit src/openptv2/gui/background_nb.py -- --yaml path/to/parameters_Run1.yaml
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import contextlib
    import io
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go

    return Path, contextlib, go, io, mo, np, px


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Median background

    Per pixel, the median of frames spread through the run is the scene without the particles (walls, wires,
    reflections). Subtracting it before detection removes the scene; the high-pass is then skipped. Build it, compare
    the detections, and save it: the run then uses it (`masking.median_background: true`).
    """)
    return


@app.cell
def _(mo):
    yaml_ui = mo.ui.text(value=mo.cli_args().get("yaml", ""), label="parameters_*.yaml", full_width=True)
    yaml_ui
    return (yaml_ui,)


@app.cell
def _(Path, contextlib, io, mo, yaml_ui):
    mo.stop(not yaml_ui.value, mo.md("Enter the path of a parameters YAML."))
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import py_start_proc_c

    yaml_path = Path(yaml_ui.value).expanduser().resolve()
    pm = ParameterManager()
    pm.from_yaml(yaml_path)
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, spar, _vpar, _track, tpar, _cals, _epar = py_start_proc_c(pm)
    masking = pm.get_parameter("masking") or {}
    seq = pm.get_parameter("sequence") or {}
    return cpar, masking, pm, seq, tpar, yaml_path


@app.cell
def _(masking, mo):
    from openptv2.config.parameter_models import default

    frames_ui = mo.ui.slider(10, 200, value=int(masking.get("background_frames", default("masking", "background_frames"))), step=10,
                             label="frames for the background", show_value=True)
    percentile_ui = mo.ui.slider(5, 50, value=int(masking.get("background_percentile", default("masking", "background_percentile"))), step=5,
                                 label="percentile (50 = median)", show_value=True)
    few_ui = mo.ui.checkbox(value=bool(masking.get("background_allow_few_frames", default("masking", "background_allow_few_frames"))),
                            label="allow fewer than 20 frames")
    build_ui = mo.ui.run_button(label="Build the background")
    mo.hstack([frames_ui, percentile_ui, few_ui, build_ui], justify="start")
    return build_ui, few_ui, frames_ui, percentile_ui


@app.cell
def _(build_ui, few_ui, frames_ui, mo, percentile_ui, pm):
    mo.stop(not build_ui.value, mo.md("Press **Build the background**."))
    from openptv2.background import build_backgrounds

    try:
        backgrounds, used = build_backgrounds(pm, allow_few_frames=few_ui.value, log=lambda _m: None,
                                              n_frames=frames_ui.value, percentile=percentile_ui.value)
    except ValueError as exc:
        mo.stop(True, mo.callout(mo.md(str(exc)), kind="danger"))
    mo.md(f"Built from {len(used)} frames ({used[0]} .. {used[-1]}), percentile {percentile_ui.value}.")
    return backgrounds, used


@app.cell
def _(backgrounds, mo, seq):
    camera_ui = mo.ui.dropdown({f"camera {c + 1}": c for c in range(len(backgrounds))}, value="camera 1",
                               label="camera")
    frame_ui = mo.ui.number(value=int(seq["first"]), start=int(seq["first"]),
                            stop=int(seq["last"]), step=1, label="frame")
    mo.hstack([camera_ui, frame_ui], justify="start")
    return camera_ui, frame_ui


@app.cell
def _(backgrounds, camera_ui, contextlib, cpar, frame_ui, io, np, pm, tpar, yaml_path):
    from openptv2.background import subtract_background
    from openptv2.pipeline.ptv import (
        DEFAULT_HIGHPASS_FILTER_SIZE,
        _ParamView,
        read_frame_images,
        simple_highpass,
    )
    from openptv2.segmentation import target_recognition

    cam = int(camera_ui.value)
    bases = [b if b == "---" else str(yaml_path.parent / b) for b in (pm.get_parameter("sequence") or {})["base_name"]]
    view = _ParamView(ptv=pm.get_parameter("ptv") or {}, masking={})
    with contextlib.redirect_stdout(io.StringIO()):
        raw = read_frame_images(view, bases, len(backgrounds), int(frame_ui.value))[cam]
    size = (pm.get_parameter("ptv") or {}).get("highpass_size", DEFAULT_HIGHPASS_FILTER_SIZE)
    today = np.asarray(simple_highpass(raw, cpar, size), np.uint8)
    subtracted = subtract_background(raw, backgrounds[cam])
    with contextlib.redirect_stdout(io.StringIO()):
        found_today = target_recognition(today, tpar, cam, cpar)
        found_bg = target_recognition(subtracted, tpar, cam, cpar)
    xy_today = np.array([[t.x, t.y] for t in found_today]).reshape(-1, 2)
    xy_bg = np.array([[t.x, t.y] for t in found_bg]).reshape(-1, 2)
    return raw, subtracted, today, xy_bg, xy_today


@app.cell
def _(backgrounds, camera_ui, go, mo, px, raw, subtracted, today, xy_bg, xy_today):
    def panel(img, title, xy=None):
        fig = px.imshow(img, binary_string=True)
        if xy is not None and len(xy):
            fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", name="detected",
                                     marker=dict(size=7, color="rgba(0,0,0,0)", line=dict(color="red", width=1))))
        fig.update_layout(title=title, height=520, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        return fig

    mo.vstack([
        panel(raw, "raw frame"),
        panel(backgrounds[int(camera_ui.value)], "background"),
        panel(today, f"today: high-pass -- {len(xy_today)} particles detected", xy_today),
        panel(subtracted, f"background subtracted -- {len(xy_bg)} particles detected", xy_bg),
    ])
    return


@app.cell
def _(mo):
    save_ui = mo.ui.run_button(label="Save: write background/ and switch the run to it (YAML)")
    save_ui
    return (save_ui,)


@app.cell
def _(backgrounds, few_ui, frames_ui, mo, percentile_ui, pm, save_ui, used, yaml_path):
    mo.stop(not save_ui.value)
    from openptv2.background import write_backgrounds

    pm.parameters.setdefault("masking", {}).update({
        "median_background": True,
        "background_frames": int(frames_ui.value),
        "background_percentile": float(percentile_ui.value),
        "background_allow_few_frames": bool(few_ui.value),
    })
    written = write_backgrounds(pm, backgrounds, used)
    pm.to_yaml(yaml_path)
    mo.md(f"Written {len(written)} images to `{written[0].parent}`; `{yaml_path.name}` now has "
          "`masking.median_background: true`.")
    return


if __name__ == "__main__":
    app.run()
