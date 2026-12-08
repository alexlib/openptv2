"""Trajectories in 3D (marimo notebook): the tracked particles of a run, to rotate, zoom and hover over.

Reads the run store of an experiment (the linked particles and their stored 3D positions; nothing is written) and draws
every trajectory as a line, coloured by speed, depth, frame or trajectory. The cameras and the calibration target's
points can be shown with it, to see the volume where the cameras look.

    uv run --extra viz marimo run src/openptv2/gui/trajectories_3d_nb.py -- --yaml path/to/parameters_Run1.yaml
    uv run --extra viz marimo edit src/openptv2/gui/trajectories_3d_nb.py -- --yaml path/to/parameters_Run1.yaml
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
    # Trajectories in 3D

    Every linked particle of the run as a line; drag to rotate, scroll to zoom, hover for its trajectory, frame and speed.
    """)


@app.cell
def _(mo):
    yaml_text = mo.ui.text(value=str(mo.cli_args().get("yaml") or ""), label="parameter file", full_width=True)
    yaml_text
    return (yaml_text,)


@app.cell
def _(mo, yaml_text):
    import contextlib
    import io
    import warnings
    from pathlib import Path

    import numpy as np

    from openptv2 import trajectory_fit as tf
    from openptv2.recorrespond import load_parameters
    from openptv2.storage import RunStore
    from openptv2.storage.run_store import find_existing_store

    mo.stop(not yaml_text.value, mo.md("Give the experiment's parameter file above (or `-- --yaml <file>`)."))
    yaml_path = Path(yaml_text.value).expanduser().resolve()
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        cpar, vpar, cals, _ = load_parameters(yaml_path)
    found = find_existing_store(str(yaml_path)) or find_existing_store(str(yaml_path.parent))
    mo.stop(found is None, mo.md("No run store next to this parameter file: run the pipeline first."))
    store = RunStore(found, mode="r")
    linked = store.linkage_frames()
    mo.stop(not linked, mo.md("The run store has no tracking results: run tracking first."))
    tracks = tf.read_tracks(store, linked, len(cals))  # trajectory number, frame, stored position of every point
    mo.md(f"{len(linked)} tracked frames ({linked[0]} - {linked[-1]}), {len(tracks.traj)} points in "
          f"{len(np.unique(tracks.traj))} trajectories.")
    return cals, linked, np, tracks, yaml_path


@app.cell
def _(np, tracks):
    # per point: its trajectory's length and a speed from the neighbouring frames [mm/frame]
    starts = np.flatnonzero(np.r_[True, tracks.traj[1:] != tracks.traj[:-1]])
    sizes = np.diff(np.r_[starts, len(tracks.traj)])
    length = np.repeat(sizes, sizes)
    same_next = np.r_[tracks.traj[1:] == tracks.traj[:-1], False]
    same_prev = np.r_[False, tracks.traj[1:] == tracks.traj[:-1]]
    after = np.where(same_next[:, None], np.roll(tracks.pos, -1, axis=0), tracks.pos)
    before = np.where(same_prev[:, None], np.roll(tracks.pos, 1, axis=0), tracks.pos)
    steps = same_next.astype(int) + same_prev.astype(int)
    speed = np.where(steps > 0, np.linalg.norm(after - before, axis=1) / np.maximum(steps, 1), np.nan)
    return length, speed


@app.cell
def _(length, linked, mo):
    frames_ui = mo.ui.range_slider(start=linked[0], stop=linked[-1], step=1, value=[linked[0], linked[-1]],
                                   label="frames", show_value=True)
    min_len_ui = mo.ui.slider(1, max(int(length.max()), 2), step=1, value=min(3, int(length.max())),
                              label="shortest trajectory [frames]", show_value=True)
    colour_ui = mo.ui.dropdown(["speed", "depth (z)", "frame", "trajectory"], value="speed", label="colour by")
    width_ui = mo.ui.slider(1, 8, step=1, value=3, label="line width", show_value=True)
    points_ui = mo.ui.checkbox(value=True, label="points")
    cameras_ui = mo.ui.checkbox(value=False, label="cameras")
    target_ui = mo.ui.checkbox(value=False, label="calibration target")
    most_ui = mo.ui.slider(100, 20000, step=100, value=3000, label="at most trajectories", show_value=True)
    mo.vstack([mo.hstack([frames_ui, min_len_ui, colour_ui], justify="start"),
               mo.hstack([width_ui, most_ui, points_ui, cameras_ui, target_ui], justify="start")])
    return (
        cameras_ui,
        colour_ui,
        frames_ui,
        min_len_ui,
        most_ui,
        points_ui,
        target_ui,
        width_ui,
    )


@app.cell
def _(
    cals,
    cameras_ui,
    colour_ui,
    frames_ui,
    length,
    min_len_ui,
    mo,
    most_ui,
    np,
    points_ui,
    speed,
    target_ui,
    tracks,
    width_ui,
    yaml_path,
):
    import plotly.graph_objects as go

    first, last = frames_ui.value
    keep = (tracks.frame >= first) & (tracks.frame <= last) & (length >= min_len_ui.value)
    numbers = np.unique(tracks.traj[keep])
    if len(numbers) > most_ui.value:  # an even sample, so that the browser stays responsive
        numbers = np.random.default_rng(0).choice(numbers, most_ui.value, replace=False)
        keep &= np.isin(tracks.traj, numbers)
    idx = np.flatnonzero(keep)
    values = {"speed": 1e3 * speed, "depth (z)": tracks.pos[:, 2], "frame": tracks.frame.astype(float),
              "trajectory": tracks.traj.astype(float)}[colour_ui.value]
    unit = {"speed": "um/frame", "depth (z)": "mm", "frame": "", "trajectory": ""}[colour_ui.value]
    # one trace for all lines: a NaN between trajectories breaks the line
    breaks = np.r_[False, tracks.traj[idx][1:] != tracks.traj[idx][:-1]]
    rows = np.insert(idx.astype(float), np.flatnonzero(breaks), np.nan)
    ok = np.isfinite(rows)
    take = rows[ok].astype(int)
    xyz = np.full((len(rows), 3), np.nan)
    xyz[ok] = tracks.pos[take]
    colour = np.full(len(rows), np.nan)
    colour[ok] = values[take]
    hover = np.full(len(rows), "", dtype=object)
    hover[ok] = [f"trajectory {t}<br>frame {f}<br>speed {1e3 * v:.0f} um/frame<br>x {p[0]:.2f}, y {p[1]:.2f}, z {p[2]:.2f} mm"
                 for t, f, v, p in zip(tracks.traj[take], tracks.frame[take], speed[take], tracks.pos[take])]
    scale = "Turbo" if colour_ui.value == "trajectory" else "Viridis"
    low, high = np.nanpercentile(values[idx], [2, 98]) if len(idx) else (0.0, 1.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines+markers" if points_ui.value else "lines",
        line=dict(color=colour, colorscale=scale, cmin=low, cmax=high, width=width_ui.value),
        marker=dict(size=2, color=colour, colorscale=scale, cmin=low, cmax=high,
                    colorbar=dict(title=f"{colour_ui.value} {unit}".strip(), thickness=14)),
        text=hover, hoverinfo="text", connectgaps=False, name="trajectories"))
    if cameras_ui.value:
        for c, cal in enumerate(cals):
            centre = np.asarray(cal.get_pos(), float)
            look = np.asarray(cal.get_rotation_matrix(), float)[:, 2] if hasattr(cal, "get_rotation_matrix") else -centre
            look = -look / np.linalg.norm(look) * 0.3 * np.linalg.norm(centre)
            fig.add_trace(go.Scatter3d(x=[centre[0], centre[0] + look[0]], y=[centre[1], centre[1] + look[1]],
                                       z=[centre[2], centre[2] + look[2]], mode="lines+markers+text",
                                       text=[f"camera {c + 1}", ""], marker=dict(size=[6, 0], color="#e0442b"),
                                       line=dict(color="#e0442b", width=4), name=f"camera {c + 1}"))
    if target_ui.value:
        from openptv2.autocalibration import resolve_calblock

        try:
            target = np.loadtxt(resolve_calblock(yaml_path.parent), usecols=(1, 2, 3))
            fig.add_trace(go.Scatter3d(x=target[:, 0], y=target[:, 1], z=target[:, 2], mode="markers",
                                       marker=dict(size=2.5, color="#999999"), name="calibration target", hoverinfo="skip"))
        except Exception:  # noqa: BLE001 - the target is optional decoration
            pass
    fig.update_layout(height=760, margin=dict(l=0, r=0, t=10, b=0), showlegend=cameras_ui.value or target_ui.value,
                      scene=dict(aspectmode="data", xaxis_title="x [mm]", yaxis_title="y [mm]", zaxis_title="z [mm]"))
    shown = len(np.unique(tracks.traj[idx]))
    summary = (f"{shown} trajectories, {len(idx)} points shown; speed median "
               f"{1e3 * np.nanmedian(speed[idx]):.0f} um/frame" if len(idx) else "nothing to show")
    mo.vstack([fig, mo.md(summary)])


if __name__ == "__main__":
    app.run()
