# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.17",
#     "numpy>=2",
#     "zarr>=3",
#     "plotly>=6",
#     "pyvista>=0.44",
#     "matplotlib>=3.8",
#     "imageio[ffmpeg]>=2.34",
# ]
# ///
"""Animation of the merged bubble trajectories of the two-rig setup.

Reads a merged store of scripts/plate_rigs/merge_dual_rig.py (default: trajectories_merged.zarr next to this file)
and writes two animations next to it:
  * trajectories_animation.html: interactive 3D (Plotly) with play button and frame slider, a sample of the tracks;
  * trajectories_animation.mp4:  every track (PyVista, rendered off screen).

Interactive:          uvx marimo edit --sandbox two_rig_setup_animation_marimo.py -- --store MERGED.zarr
Rebuild both files:   uv run two_rig_setup_animation_marimo.py --store MERGED.zarr
The dependencies are in the header, so neither needs the openptv2 environment.
"""

import marimo

__generated_with = "0.17.0"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    import zarr

    return Path, go, mo, np, zarr


@app.cell
def _(mo):
    mo.md("""
    # Bubble trajectories, two-rig setup: animation

    Data: the merged store given with `--store` (chamber frame: origin on the axis at mid-height, +y up;
    radius 3575 mm, height 3580 mm). Every point is a bubble; the line behind it is its path over the last frames.
    The 3D view below shows a random sample of the tracks; **Write files** saves it as HTML and renders every track
    to an MP4 with PyVista, next to the store. `uv run two_rig_setup_animation_marimo.py --store MERGED.zarr` does
    the same without the notebook.
    """)
    return


@app.cell
def _(Path, mo, np, zarr):
    STORE = Path(mo.cli_args().get("store") or mo.notebook_dir() / "trajectories_merged.zarr").expanduser().absolute()
    HERE = STORE.parent  # the animations are written next to the store
    R_CHAMBER, H_CHAMBER = 3575.0, 3580.0  # mm

    _g = zarr.open_group(str(STORE), mode="r")
    _t = _g["trajectories"]
    _tid, _frame = _t["trajid"][:], _t["time"][:]
    _order = np.lexsort((_frame, _tid))  # by track, then frame
    tid, frame = _tid[_order], _frame[_order]
    pos = (_t["pos"][:] * 1000.0)[_order]  # m -> mm
    vel = (_t["vel"][:] * 1000.0)[_order]  # m/s -> mm/s

    _info = _g["track_info"]
    _info_tid, _info_rig = _info["trajid"][:], _info["rig"][:]
    _k = np.argsort(_info_tid)
    rig = _info_rig[_k][np.searchsorted(_info_tid[_k], tid)]  # 0 = rig 1-4, 1 = rig 5-8

    _ids, _start, _count = np.unique(tid, return_index=True, return_counts=True)
    track_len = np.repeat(_count, _count)  # per point: length of its track
    FIRST, LAST = int(frame.min()), int(frame.max())
    mo.md(f"{len(_ids):,} trajectories, {len(tid):,} points, frames {FIRST}-{LAST}.")
    return FIRST, H_CHAMBER, HERE, LAST, R_CHAMBER, frame, pos, rig, tid, track_len, vel


@app.cell
def _(FIRST, LAST, mo):
    min_len = mo.ui.slider(10, 300, value=50, step=10, label="shortest track shown [frames]")
    color_by = mo.ui.dropdown(["speed", "vertical velocity", "rig"], value="speed", label="colour by")
    tail = mo.ui.slider(0, 20, value=6, label="tail [frames]")
    frames = mo.ui.range_slider(FIRST, LAST, value=[FIRST, LAST], label="frames", full_width=True)
    n_preview = mo.ui.slider(500, 6000, value=1500, step=500, label="tracks in the 3D view")
    step = mo.ui.dropdown({"1": 1, "2": 2, "5": 5}, value="2", label="3D view: every n-th frame")
    fps = mo.ui.slider(5, 30, value=10, label="MP4 frames per second")
    write = mo.ui.run_button(label="Write files (HTML + MP4)")
    mo.vstack([mo.hstack([min_len, color_by, tail]), frames, mo.hstack([n_preview, step, fps, write])])
    return color_by, fps, frames, min_len, n_preview, step, tail, write


@app.cell
def _(color_by, frame, frames, min_len, np, pos, rig, tid, track_len, vel):
    # The points shown: tracks of min_len frames or more, inside the frame range.
    _keep = (track_len >= min_len.value) & (frame >= frames.value[0]) & (frame <= frames.value[1])
    sel = dict(tid=tid[_keep], frame=frame[_keep], pos=pos[_keep].astype(np.float32))

    # Colour: one job per mode (dataviz palette): magnitude -> one blue ramp, sign -> blue/grey/red, identity -> 2 hues.
    if color_by.value == "speed":
        _v = np.linalg.norm(vel[_keep], axis=1)
        COLOR = dict(title="speed [mm/s]", cmin=0.0, cmax=float(np.percentile(_v, 99)),
                     stops=["#9dc8f7", "#519ced", "#2370cd", "#0f4a96", "#0e3d7e"])
    elif color_by.value == "vertical velocity":
        _v = vel[_keep, 1]
        _m = float(np.percentile(np.abs(_v), 99))
        COLOR = dict(title="vertical velocity [mm/s] (+ up)", cmin=-_m, cmax=_m,
                     stops=["#0f4a96", "#519ced", "#b4b4b4", "#f07a7b", "#b52a2b"])
    else:
        _v = rig[_keep].astype(float)
        COLOR = dict(title="rig", cmin=0.0, cmax=1.0, stops=["#257de0", "#f47230"],
                     categories=["rig 1–4", "rig 5–8"])
    sel["value"] = _v.astype(np.float32)
    return COLOR, sel


@app.cell
def _(np):
    def window(sel, lo, hi):
        """Rows of sel with lo <= frame <= hi (sel is sorted by track, then frame)."""
        return np.flatnonzero((sel["frame"] >= lo) & (sel["frame"] <= hi))

    def tail_lines(sel, rows):
        """Points of the tails, one NaN row between tracks so each track is its own line."""
        t = sel["tid"][rows]
        brk = np.flatnonzero(t[1:] != t[:-1]) + 1
        xyz = np.insert(sel["pos"][rows], brk, np.nan, axis=0)
        val = np.insert(sel["value"][rows], brk, 0.0)
        return xyz, val

    def chamber_lines(r, h, n=120, verticals=8):
        """Outline of the chamber: top and bottom circles and a few vertical lines, NaN-separated."""
        a = np.linspace(0, 2 * np.pi, n)
        parts = []
        for y in (-h / 2, h / 2):
            parts += [np.c_[r * np.cos(a), np.full(n, y), r * np.sin(a)], np.full((1, 3), np.nan)]
        for b in np.linspace(0, 2 * np.pi, verticals, endpoint=False):
            parts += [np.array([[r * np.cos(b), -h / 2, r * np.sin(b)], [r * np.cos(b), h / 2, r * np.sin(b)]]),
                      np.full((1, 3), np.nan)]
        return np.vstack(parts)

    return chamber_lines, tail_lines, window


@app.cell
def _(COLOR, H_CHAMBER, R_CHAMBER, chamber_lines, frames, go, n_preview, np, sel, step, tail, tail_lines, window):
    # Plotly: a random sample of tracks (seed 0), one animation frame every `step` frames.
    def plotly_animation():
        ids = np.unique(sel["tid"])
        pick = np.random.default_rng(0).choice(ids, size=min(n_preview.value, len(ids)), replace=False)
        m = np.isin(sel["tid"], pick)
        sub = {k: v[m] for k, v in sel.items()}

        s = COLOR["stops"]
        scale = ([[0.0, s[0]], [0.5, s[0]], [0.5, s[1]], [1.0, s[1]]] if "categories" in COLOR
                 else [[i / (len(s) - 1), c] for i, c in enumerate(s)])
        bar = dict(title=dict(text=COLOR["title"], side="right"), thickness=12, len=0.6, outlinewidth=0,
                   tickfont=dict(color="#666666"))
        if "categories" in COLOR:
            bar.update(tickvals=[0.25, 0.75], ticktext=COLOR["categories"])
        cmap = dict(colorscale=scale, cmin=COLOR["cmin"], cmax=COLOR["cmax"])

        def traces(f):
            xyz, val = tail_lines(sub, window(sub, f - tail.value, f))
            head = window(sub, f, f)
            p, v = sub["pos"][head], sub["value"][head]
            return [
                go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", hoverinfo="skip",
                             line=dict(color=val, width=2, **cmap)),
                go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers",
                             marker=dict(color=v, size=2.5, colorbar=bar, **cmap),
                             hovertemplate="x %{x:.0f} mm<br>y %{y:.0f} mm<br>z %{z:.0f} mm<extra></extra>"),
            ]

        shown = list(range(frames.value[0], frames.value[1] + 1, step.value))
        ch = chamber_lines(R_CHAMBER, H_CHAMBER)
        fig = go.Figure(
            data=[go.Scatter3d(x=ch[:, 0], y=ch[:, 1], z=ch[:, 2], mode="lines", hoverinfo="skip",
                               line=dict(color="#c2c2c2", width=2))] + traces(shown[0]),
            frames=[go.Frame(name=str(f), data=traces(f), traces=[1, 2]) for f in shown],
        )
        play = dict(frame=dict(duration=100 * step.value, redraw=True), fromcurrent=True, transition=dict(duration=0))
        axis = dict(backgroundcolor="#ffffff", gridcolor="#e7e7e7", zerolinecolor="#c2c2c2",
                    tickfont=dict(color="#666666"), title_font=dict(color="#666666"))
        fig.update_layout(
            title=dict(text=f"Bubble trajectories, two-rig setup · {len(pick):,} sample tracks · colour: {COLOR['title']}",
                       font=dict(color="#191919", size=16)),
            showlegend=False, height=820, paper_bgcolor="#ffffff", margin=dict(l=0, r=0, t=50, b=0),
            uirevision="keep",
            scene=dict(
                aspectmode="data",
                xaxis=dict(title="x [mm]", range=[-3700, 3700], **axis),
                yaxis=dict(title="y, up [mm]", range=[-1850, 1850], **axis),
                zaxis=dict(title="z [mm]", range=[-3700, 3700], **axis),
                camera=dict(up=dict(x=0, y=1, z=0), eye=dict(x=1.0, y=0.55, z=1.0)),
            ),
            updatemenus=[dict(type="buttons", direction="left", x=0.02, y=0.06, xanchor="left", showactive=False,
                              buttons=[dict(label="▶ play", method="animate", args=[None, play]),
                                       dict(label="❚❚ pause", method="animate",
                                            args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
            sliders=[dict(x=0.15, len=0.83, y=0.06, currentvalue=dict(prefix="frame "), pad=dict(t=0),
                          steps=[dict(label=str(f), method="animate",
                                      args=[[str(f)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                           transition=dict(duration=0))]) for f in shown])],
        )
        return fig

    fig = plotly_animation()
    fig
    return (fig,)


@app.cell
def _(COLOR, H_CHAMBER, R_CHAMBER, chamber_lines, frames, np, sel, tail, window):
    # PyVista: every track, every frame, rendered off screen into an MP4.
    def render_mp4(path, fps, size=(1600, 960)):  # both divisible by 16 (video codecs)
        import pyvista as pv
        from matplotlib.colors import LinearSegmentedColormap, ListedColormap

        s = COLOR["stops"]
        cmap = ListedColormap(s) if "categories" in COLOR else LinearSegmentedColormap.from_list("c", s)
        clim = [COLOR["cmin"], COLOR["cmax"]]
        pl = pv.Plotter(off_screen=True, window_size=size)
        pl.set_background("white")
        ch = chamber_lines(R_CHAMBER, H_CHAMBER)
        for seg in np.split(ch, np.flatnonzero(np.isnan(ch[:, 0]))):
            seg = seg[~np.isnan(seg[:, 0])]
            if len(seg) > 1:
                pl.add_mesh(pv.lines_from_points(seg), color="#c2c2c2", line_width=2)
        pl.view_vector((0.55, 0.42, 0.73), viewup=(0.0, 1.0, 0.0))
        pl.reset_camera()  # fits the chamber outline, the only thing drawn so far
        pl.camera.zoom(1.4)
        cam = pl.camera  # pan down a little, so the bottom of the chamber clears the colour bar
        cam.focal_point = tuple(np.add(cam.focal_point, (0.0, -450.0, 0.0)))
        cam.position = tuple(np.add(cam.position, (0.0, -450.0, 0.0)))
        pl.add_axes(xlabel="x", ylabel="y (up)", zlabel="z", color="#666666", line_width=2)
        bar = dict(title="", color="#666666", vertical=False, position_x=0.36, position_y=0.02,
                   width=0.36, height=0.06, fmt="%.0f", n_labels=5, label_font_size=12)
        if "categories" not in COLOR:  # the bar's own title collides with its labels: draw it beside the bar
            pl.add_text(COLOR["title"], position=(int(0.36 * size[0]) - 250, 22), font_size=10, color="#666666")
        if "categories" in COLOR:
            pl.add_legend([(c, s[i]) for i, c in enumerate(COLOR["categories"])], bcolor="white", face="circle",
                          size=(0.12, 0.08), loc="upper right")
        pl.open_movie(str(path), framerate=fps, quality=6)
        for f in range(frames.value[0], frames.value[1] + 1):
            rows = window(sel, f - tail.value, f)
            t = sel["tid"][rows]
            brk = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1, len(rows)]
            runs = np.c_[brk[:-1], brk[1:]]
            runs = runs[runs[:, 1] - runs[:, 0] > 1]
            if len(runs):
                cells = np.concatenate([np.r_[b - a, np.arange(a, b)] for a, b in runs])
                lines = pv.PolyData(sel["pos"][rows].astype(float), lines=cells)
                lines["v"] = sel["value"][rows]
                pl.add_mesh(lines, scalars="v", cmap=cmap, clim=clim, line_width=2, name="tails",
                            show_scalar_bar=False)
            else:
                pl.remove_actor("tails")
            head = window(sel, f, f)
            pts = pv.PolyData(sel["pos"][head].astype(float))
            pts["v"] = sel["value"][head]
            pl.add_mesh(pts, scalars="v", cmap=cmap, clim=clim, point_size=5, render_points_as_spheres=True,
                        name="heads", show_scalar_bar="categories" not in COLOR, scalar_bar_args=bar)
            pl.add_text(f"frame {f}   ·   {len(head):,} bubbles", position=(24, size[1] - 44), font_size=11,
                        color="#191919", name="label")
            pl.write_frame()
        pl.close()
        return path

    return (render_mp4,)


@app.cell
def _(HERE, fig, fps, mo, render_mp4, write):
    # Writes the files when the button is pressed, and always when run as a script (uv run <this file>).
    if write.value or mo.app_meta().mode == "script":
        html = HERE / "trajectories_animation.html"
        fig.write_html(html, include_plotlyjs=True, auto_play=False)
        print(f"wrote {html}")
        mp4 = render_mp4(HERE / "trajectories_animation.mp4", fps=fps.value)
        print(f"wrote {mp4}")
        out = mo.vstack([mo.md(f"Wrote `{html.name}` and `{mp4.name}`."), mo.video(src=str(mp4), controls=True, width=960)])
    else:
        out = mo.md("Press **Write files** to save the HTML and render the MP4 (all tracks; takes a few minutes).")
    out
    return


if __name__ == "__main__":
    app.run()
