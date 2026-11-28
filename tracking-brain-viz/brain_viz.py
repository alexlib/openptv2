# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy>=2.0.0",
#     "plotly>=5.0.0",
#     "scipy>=1.11.0",
#     "imageio>=2.19.0",
#     "zarr>=2.18.0",
# ]
# ///

"""Tracking brain viz: one particle, 3D neighbourhood + trail, 4 camera crops.

Workflow:
  1. N frames are read (3D correspondences + linkage + raw images).
  2. Pick ONE particle (3D row at start frame t0).
  3. 3D view: zoom into its position, neighbours with other symbols,
     optionally positions of frames t+1..t+3, and the tracked path
     (linkage chain) as a dashed line.
  4. 4 camera crops: the same particle centered, neighbours around it.
  5. Scroll frames forward/backward: the particle stays centered everywhere.

Run:  uv run marimo run tracking-brain-viz/brain_viz.py
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from scipy.spatial import cKDTree

    return cKDTree, go, mo, np


@app.cell
def _(mo):
    mo.md("""
    # Tracking brain viz — one particle

    **1.** Pick a 3D particle (start frame + row). **2.** Look at its 3D
    neighbourhood and its tracked path. **3.** See the same particle in
    all 4 cameras. **4.** Scroll time — the particle stays centered.
    """)
    return


@app.cell
def _(mo):
    zarr_path = mo.ui.text(value="test_data/test_cavity/run.zarr", label="zarr")
    img_dir = mo.ui.text(value="test_data/test_cavity/img", label="img dir")
    start_frame = mo.ui.number(value=10000, label="start frame t0")
    n_frames = mo.ui.slider(2, 8, step=1, value=4, label="N frames")
    prow = mo.ui.number(value=0, label="3D row at t0")
    # old-ptv.tcl style picking: anchor cam + snap to nearest detection
    # (mirrors right-click nearest_neighbour_geo), overrides 3D row if found
    anchor_cam = mo.ui.number(value=1, label="anchor cam")
    snap_on = mo.ui.checkbox(value=False, label="snap to nearest detection")
    snap_x = mo.ui.number(value=640, label="snap x px")
    snap_y = mo.ui.number(value=512, label="snap y px")
    snap_tol = mo.ui.number(value=15, label="snap tol px")
    # old-ptv.tcl "Zoom corr" presets: discrete factors, not a free slider
    zoomf = mo.ui.dropdown({f"{z}x": z for z in (1, 2, 4, 8, 16)}, value="4x",
                           label="zoom")
    radius_mm = mo.ui.slider(2, 60, step=1, value=12, label="neighbourhood radius mm")
    show_next = mo.ui.checkbox(value=False, label="3D: also show t+1..t+3 positions")
    show_path = mo.ui.checkbox(value=True, label="3D: tracked path (dashed)")
    show_image = mo.ui.checkbox(value=True, label="cams: raw image")
    show_ids = mo.ui.checkbox(value=True, label="cams: target ids")
    show_others = mo.ui.checkbox(value=False, label="cams: other targets in crop")
    decision_cam = mo.ui.number(value=1, label="decision cam (before/after)")
    mo.sidebar(
        [
            mo.md("### Data"),
            zarr_path, img_dir, start_frame, n_frames, prow,
            mo.md("### Pick (anchor-cam snap à la ptv.tcl right-click)"),
            anchor_cam, snap_on, snap_x, snap_y, snap_tol,
            mo.md("### View"),
            radius_mm, zoomf, decision_cam,
            mo.md("### Layers"),
            show_next, show_path, show_image, show_ids, show_others,
        ]
    )
    return (
        anchor_cam,
        decision_cam,
        img_dir,
        n_frames,
        prow,
        radius_mm,
        show_ids,
        show_image,
        show_next,
        show_others,
        show_path,
        snap_on,
        snap_tol,
        snap_x,
        snap_y,
        start_frame,
        zarr_path,
        zoomf,
    )


@app.cell
def _(get_k, n_frames, start_frame):
    # frame index comes from the timeline cell under the camera row
    _n = int(n_frames.value)
    _k = max(0, min(int(get_k()), _n - 1))
    t0, nframes, kscroll = int(start_frame.value), _n, _k
    return kscroll, nframes, t0


@app.cell
def _(img_dir, np, zarr_path):
    from pathlib import Path

    import imageio.v2 as iio

    from openptv2.storage import RunStore

    _store = RunStore(str(Path(zarr_path.value)), mode="r")
    _imgdir = Path(img_dir.value)

    def load_image(_cam1, _f):
        for _name in (f"cam{_cam1}.{_f}", f"Cam{_cam1}.{_f}"):
            _p = _imgdir / _name
            if _p.exists():
                try:
                    _a = np.asarray(iio.imread(str(_p)))
                except Exception:
                    return None
                # plotly's image trace draws colour arrays only: a grey image (2D, 8 or 16
                # bit, as the cameras write them) would show as an empty panel
                if _a.dtype != np.uint8:
                    _a = (_a.astype(float) * (255.0 / max(float(_a.max()), 1.0))).astype(np.uint8)
                if _a.ndim == 2:
                    _a = np.repeat(_a[:, :, None], 3, axis=2)
                return _a[:, :, :3]
        return None

    def load_targets(_cam0, _f):
        try:
            return np.asarray(_store.root[f"targets/cam_{_cam0}/frame_{_f:06d}"])
        except KeyError:
            return np.zeros((0, 8))

    def load_corr(_f):
        # through the store API: it returns the aligned positions when track.align_4cam
        # wrote any (what the tracker saw), and handles the stored layout
        try:
            _pos, _ids = _store.read_correspondences(_f)
            return np.asarray(_pos), np.asarray(_ids).astype(int)
        except Exception:
            return np.zeros((0, 3)), np.zeros((0, 0), dtype=int)

    def _load_link(_f, _name="ptv_is"):
        # Runs keep their links in blocks (linkage/<name>/block_*), not in one array per
        # frame, so reading the frame arrays directly finds nothing.
        try:
            _prev, _next, _pos = _store.read_linkage(_f, _name)
            return np.asarray(_prev).astype(int), np.asarray(_next).astype(int)
        except Exception:
            return None, None

    def load_next(_f):
        return _load_link(_f)[1]

    def load_prev(_f):
        return _load_link(_f)[0]

    sncams = len(_store.target_cameras())
    return load_corr, load_image, load_next, load_prev, load_targets, sncams


@app.cell
def _(
    anchor_cam,
    cKDTree,
    kscroll,
    load_corr,
    load_next,
    load_targets,
    nframes,
    np,
    prow,
    radius_mm,
    snap_on,
    snap_tol,
    snap_x,
    snap_y,
    sncams,
    start_frame,
    t0,
):
    # --- the particle through time: follow linkage `next` from (t0, r0) ---
    r0 = int(prow.value)
    pick_note = f"row {r0} (typed)"
    if snap_on.value:
        # nearest detection in the anchor cam, like old right-click snap
        _ac = int(anchor_cam.value) - 1
        try:
            _tg = load_targets(_ac, int(start_frame.value))
        except Exception:
            _tg = np.zeros((0, 8))
        if len(_tg):
            _d = np.hypot(_tg[:, 1] - float(snap_x.value),
                           _tg[:, 2] - float(snap_y.value))
            _bi = int(np.argmin(_d))
            if float(_d[_bi]) <= float(snap_tol.value):
                _tid = int(_tg[_bi, 0])
                _pos0, _cids0 = load_corr(int(start_frame.value))
                _hits = np.flatnonzero(
                    (_cids0[:, _ac] == _tid)) if _ac < _cids0.shape[1] else []
                if len(_hits):
                    r0 = int(_hits[0])
                    pick_note = (f"snapped to tid {_tid} in cam {_ac + 1} "
                                 f"(d={float(_d[_bi]):.1f}px) → row {r0}")
                else:
                    pick_note = f"tid {_tid} has no 3D row — kept row {r0}"
            else:
                pick_note = (f"no detection within {snap_tol.value}px "
                             f"(nearest {float(_d[_bi]):.1f}px) — kept row {r0}")
    frames = [t0 + _i for _i in range(nframes)]
    pos, cids = {}, {}
    for _f in frames:
        _p, _c = load_corr(_f)
        pos[_f], cids[_f] = _p, _c
    chain = {}  # frame -> 3D row of OUR particle (-1 = track ends / no data)
    _r = r0 if 0 <= r0 < len(pos[t0]) else -1
    chain[t0] = _r
    for _f in frames[:-1]:
        _nx = load_next(_f)
        if _r >= 0 and _nx is not None and 0 <= _r < len(_nx):
            _r = int(_nx[_r])
        else:
            _r = -1
        chain[_f + 1] = _r
    # trail 3D positions (dashed path)
    trail_xyz, trail_ok = [], []
    for _f in frames:
        _r = chain[_f]
        if _r >= 0 and _r < len(pos[_f]):
            trail_xyz.append(pos[_f][_r])
            trail_ok.append(True)
        else:
            trail_ok.append(False)
    # current scroll frame: center = particle pos, else last known pos
    fcur = t0 + kscroll
    rcur = chain[fcur]
    center = None
    if rcur >= 0 and rcur < len(pos[fcur]):
        center = pos[fcur][rcur]
    elif len(trail_xyz):
        center = trail_xyz[-1]
    # neighbours at scroll frame: ball around center
    nbr_rows = []
    if center is not None and len(pos[fcur]):
        _q = cKDTree(pos[fcur]).query_ball_point(np.asarray(center),
                                                 r=float(radius_mm.value))
        nbr_rows = [int(_i) for _i in _q if int(_i) != rcur]
    # per-cam 2D lookups at scroll frame
    xycur = {}
    for _c in range(sncams):
        _tg = load_targets(_c, fcur)
        xycur[_c] = {int(_row[0]): (float(_row[1]), float(_row[2])) for _row in _tg}
    state = {
        "frames": frames, "fcur": fcur, "r0": r0, "rcur": rcur,
        "chain": chain, "trail_xyz": trail_xyz, "trail_ok": trail_ok,
        "center": center, "nbr_rows": nbr_rows,
        "pos": pos, "cids": cids, "pick_note": pick_note,
    }
    return state, xycur


@app.cell
def _(anchor_cam, load_targets, mo, state):
    _c = " → ".join(
        f"{_f}:r{_r}" if _r >= 0 else f"{_f}:✕" for _f, _r in state["chain"].items()
    )
    _live = "alive" if state["rcur"] >= 0 else "track ended — view frozen at last position"
    # old-ptv.tcl printf: pnr n nx ny sumg + 3D pos + per-cam tids
    _feat = ""
    try:
        _ac = int(anchor_cam.value) - 1
        _tg = load_targets(_ac, state["frames"][0])
        _tid = None
        if 0 <= state["r0"] < state["cids"][state["frames"][0]].shape[0]:
            _cids0 = state["cids"][state["frames"][0]]
            if _ac < _cids0.shape[1]:
                _tid = int(_cids0[state["r0"], _ac])
        _rows = _tg[_tg[:, 0] == _tid] if _tid is not None and _tid >= 0 else []
        if len(_rows):
            _r = _rows[0]
            _feat = (f" &nbsp;|&nbsp; tid {_tid}: x={_r[1]:.1f} y={_r[2]:.1f} "
                     f"n={int(_r[3])} nx={int(_r[4])} ny={int(_r[5])} sumg={int(_r[6])}")
    except Exception:
        pass
    mo.md(f"**Pick:** {state['pick_note']}{_feat}<br>"
          f"**Path:** {_c} &nbsp;|&nbsp; at frame {state['fcur']}: {_live} &nbsp;|&nbsp; "
          f"{len(state['nbr_rows'])} neighbours")
    return


@app.cell
def _(go, np, radius_mm, show_next, show_path, state):
    # --- 3D view: neighbourhood at t0 region + trail + optional next frames ---
    _fig = go.Figure()
    _t0 = state["frames"][0]
    _p0 = state["pos"][_t0]
    if len(_p0) and state["r0"] >= 0:
        _sel = _p0[state["r0"]]
        _fig.add_trace(go.Scatter3d(
            x=_p0[:, 0], y=_p0[:, 1], z=_p0[:, 2], mode="markers",
            marker=dict(size=2, color="steelblue"), name="t0 cloud",
            hovertext=[f"3D:{_i}" for _i in range(len(_p0))]))
        from scipy.spatial import cKDTree as _T
        _nb = _T(_p0).query_ball_point(_sel, r=float(radius_mm.value))
        _nb = [_i for _i in _nb if _i != state["r0"]]
        if _nb:
            _pn = _p0[np.array(_nb)]
            _fig.add_trace(go.Scatter3d(
                x=_pn[:, 0], y=_pn[:, 1], z=_pn[:, 2], mode="markers",
                marker=dict(size=5, color="orange", symbol="circle"),
                name="neighbours"))
        _fig.add_trace(go.Scatter3d(
            x=[_sel[0]], y=[_sel[1]], z=[_sel[2]], mode="markers",
            marker=dict(size=9, color="red", symbol="diamond"),
            name=f"selected 3D:{state['r0']}"))
        if show_next.value:
            for _f in state["frames"][1:]:
                _p = state["pos"][_f]
                if len(_p):
                    _fig.add_trace(go.Scatter3d(
                        x=_p[:, 0], y=_p[:, 1], z=_p[:, 2], mode="markers",
                        marker=dict(size=2, color="gray", opacity=0.35),
                        name=f"frame {_f}"))
        if show_path.value and len(state["trail_xyz"]) >= 2:
            _tr = np.array(state["trail_xyz"])
            _fig.add_trace(go.Scatter3d(
                x=_tr[:, 0], y=_tr[:, 1], z=_tr[:, 2], mode="lines+markers",
                line=dict(color="red", width=4, dash="dash"),
                marker=dict(size=4, color="red"), name="tracked path"))
        if state["center"] is not None:
            _cc = np.asarray(state["center"])
            _fig.add_trace(go.Scatter3d(
                x=[_cc[0]], y=[_cc[1]], z=[_cc[2]], mode="markers",
                marker=dict(size=12, color="cyan", symbol="circle-open",
                            line=dict(width=3)), name=f"now @ {state['fcur']}"))
        _lo, _hi = _sel - float(radius_mm.value) - 3, _sel + float(radius_mm.value) + 3
        _fig.update_layout(scene=dict(
            xaxis=dict(range=[_lo[0], _hi[0]]),
            yaxis=dict(range=[_lo[1], _hi[1]]),
            zaxis=dict(range=[_lo[2], _hi[2]]), aspectmode="cube"))
    else:
        _fig.add_annotation(text=f"no 3D row {state['r0']} at frame {_t0}")
    _fig.update_layout(height=520, title_text="3D neighbourhood: red diamond = selected, "
                                              "orange = neighbours, dashed = tracked path, "
                                              "cyan ring = scroll position")
    _fig
    return


@app.cell
def _(
    go,
    load_image,
    load_targets,
    show_ids,
    show_image,
    show_others,
    sncams,
    state,
    xycur,
    zoomf,
):
    # --- 4 camera crops at scroll frame, particle centered, neighbours around ---
    # old-ptv.tcl "Zoom corr": one zoom factor everywhere; anchor cam defines
    # the center, other cams recenter via correspondences (their epipolar
    # geometry did the same). Per-cam colors echo the old epipolar palette.
    SEL_COLORS = ["yellow", "lime", "red", "cyan"]
    from plotly.subplots import make_subplots as _ms
    _fig = _ms(rows=1, cols=sncams,
               subplot_titles=[f"cam{c + 1} @ f={state['fcur']}" for c in range(sncams)])
    _f, _r = state["fcur"], state["rcur"]
    _cids = state["cids"][_f]
    _pts_all = []  # per cam: list of (x, y, kind, row3d, tid)
    for _c in range(sncams):
        _pts = []
        if _r >= 0 and _r < _cids.shape[0] and _c < _cids.shape[1]:
            _tid = int(_cids[_r, _c])
            if _tid in xycur[_c]:
                _pts.append((*xycur[_c][_tid], "sel", _r, _tid))
        for _nr in state["nbr_rows"]:
            if _nr < _cids.shape[0] and _c < _cids.shape[1]:
                _nt = int(_cids[_nr, _c])
                if _nt in xycur[_c]:
                    _pts.append((*xycur[_c][_nt], "nbr", _nr, _nt))
        _pts_all.append(_pts)
    for _c in range(sncams):
        _pts = _pts_all[_c]
        _img = load_image(_c + 1, _f)
        _zf = int(zoomf.value)
        if _pts and _img is not None and _zf > 1:
            _half = int(512 / _zf)
            _cx = _pts[0][0]  # anchor on OUR particle, neighbours ride along
            _cy = _pts[0][1]
            _x0 = max(0, int(_cx) - _half)
            _x1 = min(_img.shape[1], int(_cx) + _half)
            _y0 = max(0, int(_cy) - _half)
            _y1 = min(_img.shape[0], int(_cy) + _half)
        else:
            _x0, _x1, _y0, _y1 = 0, 1280, 0, 1024
        _xa = "x" if _c == 0 else f"x{_c + 1}"
        if show_image.value and _img is not None:
            _fig.add_trace(go.Image(z=_img[_y0:_y1, _x0:_x1],
                                    x0=_x0, y0=_y0, dx=1, dy=1),
                           row=1, col=_c + 1)
        elif show_others.value:
            _tg = load_targets(_c, _f)
            if len(_tg):
                _fig.add_trace(go.Scatter(x=_tg[:, 1], y=_tg[:, 2], mode="markers",
                                          marker=dict(size=3, color="gray")),
                               row=1, col=_c + 1)
        for (_x, _y, _kind, _rd, _tid) in _pts:
            _col = SEL_COLORS[_c % len(SEL_COLORS)] if _kind == "sel" else "orange"
            _fig.add_trace(go.Scatter(
                x=[_x], y=[_y],
                mode="markers+text" if show_ids.value else "markers",
                marker=dict(size=13 if _kind == "sel" else 9, color=_col,
                            symbol="diamond" if _kind == "sel" else "circle",
                            line=dict(width=2, color="black")),
                text=[f"3D:{_rd}/t:{_tid}"] if show_ids.value else None,
                textposition="top center", name=_kind), row=1, col=_c + 1)
        # motion feel: ghosts = our particle's positions at the other window
        # frames (faint); arrow = displacement since previous frame
        _chain = state["chain"]
        _frames = state["frames"]
        _self_xy = None
        for _gf in _frames:
            _gr = _chain.get(_gf, -1)
            if _gr is None or _gr < 0:
                continue
            _gc = state["cids"][_gf]
            if _gr >= _gc.shape[0] or _c >= _gc.shape[1]:
                continue
            _gt = int(_gc[_gr, _c])
            _gtg = load_targets(_c, _gf)
            _lut = {int(_row[0]): (float(_row[1]), float(_row[2])) for _row in _gtg}
            if _gt not in _lut:
                continue
            _gx, _gy = _lut[_gt]
            if _gf == _f:
                _self_xy = (_gx, _gy)
            else:
                _fig.add_trace(go.Scatter(
                    x=[_gx], y=[_gy], mode="markers+text",
                    marker=dict(size=8, color="white", opacity=0.55,
                                line=dict(width=1.5, color="black")),
                    text=[f"t{_gf - _frames[0]}"], textposition="bottom center",
                    name="ghost"), row=1, col=_c + 1)
        _prev = [x for x in _frames if x < _f]
        if _prev and _self_xy is not None:
            _pf = _prev[-1]
            _pr = _chain.get(_pf, -1)
            if _pr is not None and _pr >= 0:
                _pc = state["cids"][_pf]
                if _pr < _pc.shape[0] and _c < _pc.shape[1]:
                    _pt = int(_pc[_pr, _c])
                    _ptg = load_targets(_c, _pf)
                    _pl = {int(_row[0]): (float(_row[1]), float(_row[2]))
                           for _row in _ptg}
                    if _pt in _pl:
                        _fig.add_annotation(
                            x=_self_xy[0], y=_self_xy[1],
                            ax=_pl[_pt][0], ay=_pl[_pt][1],
                            xref=_xa, yref=("y" if _c == 0 else f"y{_c + 1}"),
                            showarrow=True, arrowhead=2, arrowsize=1.5,
                            arrowwidth=2, arrowcolor="white",
                            row=1, col=_c + 1)
        if not _pts:
            _fig.add_annotation(text="particle not seen in this cam",
                                x=640, y=512, showarrow=False, row=1, col=_c + 1)
        _fig.update_xaxes(range=[_x0, _x1], row=1, col=_c + 1)
        _fig.update_yaxes(range=[_y1, _y0], row=1, col=_c + 1, scaleanchor=_xa)
    _fig.update_layout(height=420, showlegend=False,
                       title_text=f"frame {_f} @ {zoomf.value}x: diamond = our particle "
                                  f"(3D:{_r}), orange = neighbours, "
                                  "white ghosts = same particle at other frames, "
                                  "arrow = step since previous frame")
    _fig
    return


@app.cell
def _(mo):
    # Single source of truth for the frame index: the slider (it answers to arrow keys when
    # focused) and the step buttons below set it. In its own cell so that the timeline cell
    # re-runs, and the slider follows the buttons, whenever it changes.
    get_k, set_k = mo.state(0)
    return get_k, set_k


@app.cell
def _(get_k, mo, n_frames, set_k, start_frame):
    # timeline directly under the figure: eyes stay on the cameras while stepping.
    # The three inputs are bound to GLOBAL names on purpose: marimo keeps a UI element alive
    # (and its callback working) only while a global variable refers to it. As underscore
    # locals they were rendered once, collected, and every click did nothing.
    _n = int(n_frames.value)
    _k = max(0, min(int(get_k()), _n - 1))
    timeline_prev = mo.ui.button(
        label="◀ prev", on_click=lambda _: set_k(lambda _v: max(0, _v - 1)))
    timeline_next = mo.ui.button(
        label="next ▶", on_click=lambda _: set_k(lambda _v: min(_n - 1, _v + 1)))
    timeline_slider = mo.ui.slider(
        0, _n - 1, value=_k, on_change=set_k,
        label=f"time: frame {int(start_frame.value)} + k")
    mo.hstack([timeline_prev, timeline_slider, timeline_next], justify="center", gap=1)
    return timeline_next, timeline_prev, timeline_slider


@app.cell
def _(
    np,
    cKDTree,
    mo,
    state,
    radius_mm,
    decision_cam,
    load_corr,
    load_prev,
    load_targets,
    tstore,
    sncams,
):
    # --- LINK INTERROGATION for step fcur -> fcur+1 of OUR particle ---
    # prediction (constant velocity, like trackcorr X2 and two-phase):
    #   pred = 2*pos[f] - pos[f-1], or pos[f] with no history.
    # choice set: every f+1 row within radius_mm of pred, ranked by d3D.
    # winner: stored linkage. steals: prev-pointers owned by other rows.
    _f0, _f1 = state["fcur"], state["fcur"] + 1
    _r = state["rcur"]
    _p0, _c0 = state["pos"][_f0], state["cids"][_f0]
    _p1, _c1 = load_corr(_f1)
    _gate = float(radius_mm.value)
    _rows, _note, _prev_row = [], "", None
    if _r < 0 or _r >= len(_p0):
        _note = "our particle has no row here — move the timeline back"
    elif not len(_p1):
        _note = f"no 3D data at frame {_f1}"
    else:
        _prev_row = None
        for _f, _rr in state["chain"].items():
            if _f == _f0 - 1 and _rr is not None and _rr >= 0:
                _pprev, _ = load_corr(_f)
                if _rr < len(_pprev):
                    _prev_row = _pprev[_rr]
        _pred = 2 * _p0[_r] - _prev_row if _prev_row is not None else _p0[_r].copy()
        _pd = np.linalg.norm(_p1 - _pred, axis=1)
        _cand = np.flatnonzero(_pd <= _gate)
        _prev1 = load_prev(_f1)
        if _prev1 is None:
            _prev1 = np.full(len(_p1), -9)
        _win = state["chain"].get(_f1, -1)
        _win = _win if _win is not None else -1
        # contenders for our winner: other f0 rows within gate of winner pos
        _cont = set()
        if 0 <= _win < len(_p1):
            _q = cKDTree(_p0).query_ball_point(_p1[_win], r=_gate)
            _cont = {int(_i) for _i in _q if int(_i) != _r}
        for _ci in _cand[np.argsort(_pd[_cand], kind="stable")]:
            _ci = int(_ci)
            _d2 = {}
            for _c in range(sncams):
                _a = _c0[_r, _c] if _c < _c0.shape[1] else -1
                _b = _c1[_ci, _c] if _c < _c1.shape[1] else -1
                _ta = {int(_row[0]): (float(_row[1]), float(_row[2]))
                       for _row in load_targets(_c, _f0)}
                _tb = {int(_row[0]): (float(_row[1]), float(_row[2]))
                       for _row in load_targets(_c, _f1)}
                if _a in _ta and _b in _tb:
                    _d2[_c] = round(float(np.hypot(_tb[_b][0] - _ta[_a][0],
                                                  _tb[_b][1] - _ta[_a][1])), 1)
            _owner = int(_prev1[_ci]) if _ci < len(_prev1) else -9
            if _ci == _win:
                _v = "WINNER"
            elif _owner >= 0 and _owner != _r:
                _v = f"stolen by 3D:{_owner}"
            elif _owner == _r:
                _v = "linked (not via chain?)"
            else:
                _v = "free"
            _row = {"cand_3d": _ci, "d3D": round(float(_pd[_ci]), 2),
                    "freq": len(_d2), "owner_prev": _owner, "verdict": _v}
            for _c in range(sncams):
                _row[f"d2d_c{_c + 1}"] = _d2.get(_c, None)
            _rows.append(_row)
    decision = {"f0": _f0, "f1": _f1, "r": _r, "gate": _gate,
                "rows": _rows, "note": _note,
                "winner": state["chain"].get(_f1, -1),
                "pred": (2 * _p0[_r] - _prev_row).tolist()
                if not _note and _prev_row is not None else None}
    if _note:
        mo.md(f"**Link interrogation {_f0}→{_f1}:** {_note}")
    else:
        mo.vstack([
            mo.md(f"**Link interrogation {_f0} (3D:{_r}) → {_f1}:** "
                  f"{len(_rows)} candidates in {_gate} mm gate, "
                  f"ranked by distance to prediction. "
                  f"Winner = stored linkage; owner = stored prev-pointer."),
            mo.ui.table(_rows, selection=None),
        ])
    return (decision,)


@app.cell
def _(
    np,
    go,
    make_subplots,
    decision,
    state,
    decision_cam,
    zoomf,
    load_corr,
    load_image,
    load_targets,
    show_image,
    show_ids,
):
    # --- before/after crops in ONE camera: prediction + numbered candidates ---
    from plotly.subplots import make_subplots as _ms
    _dc = int(decision_cam.value) - 1
    _fig = _ms(rows=1, cols=2,
               subplot_titles=[f"f={decision['f0']} (ours, diamond)",
                               f"f={decision['f1']} (prediction +, candidates)"])
    _f0, _f1, _r = decision["f0"], decision["f1"], decision["r"]
    _pred_xy, _self_xy = None, None
    if not decision["note"]:
        _p0, _c0 = state["pos"][_f0], state["cids"][_f0]
        _p1, _c1 = load_corr(_f1)  # may be outside the N-frame window
        _t0 = {int(_row[0]): (float(_row[1]), float(_row[2]))
               for _row in load_targets(_dc, _f0)}
        _t1 = {int(_row[0]): (float(_row[1]), float(_row[2]))
               for _row in load_targets(_dc, _f1)}
        _ta = int(_c0[_r, _dc]) if _dc < _c0.shape[1] else -1
        _self_xy = _t0.get(_ta)
        # prediction in pixels: nearest honest anchor = our measured pos;
        # 3D pred shown in the 3D view; here mark candidates vs winner.
        _cands = {}  # cand row -> (x, y)
        for _cd in decision["rows"]:
            _ci = _cd["cand_3d"]
            _tb = int(_c1[_ci, _dc]) if _dc < _c1.shape[1] else -1
            if _tb in _t1:
                _cands[_ci] = _t1[_tb]
        for _k, (_ff, _tpos, _extra) in enumerate([
                (_f0, _self_xy, [("sel", _self_xy, "lime", 13)] if _self_xy else []),
                (_f1, None, [])]):
            _img = load_image(_dc + 1, _ff)
            # the after-panel is centred on our particle too (it was the middle of a 1280x1024
            # image, so the candidates only showed if the particle happened to be there)
            _ax = _tpos or _self_xy or (640, 512)
            _zf = int(zoomf.value)
            if _img is not None and _zf > 1:
                _half = int(512 / _zf)
                _x0 = max(0, int(_ax[0]) - _half)
                _x1 = min(_img.shape[1], int(_ax[0]) + _half)
                _y0 = max(0, int(_ax[1]) - _half)
                _y1 = min(_img.shape[0], int(_ax[1]) + _half)
            else:
                _x0, _x1, _y0, _y1 = 0, 1280, 0, 1024
            if show_image.value and _img is not None:
                _fig.add_trace(go.Image(z=_img[_y0:_y1, _x0:_x1],
                                        x0=_x0, y0=_y0, dx=1, dy=1),
                               row=1, col=_k + 1)
            if _k == 0 and _self_xy:
                _fig.add_trace(go.Scatter(
                    x=[_self_xy[0]], y=[_self_xy[1]], mode="markers+text",
                    marker=dict(size=13, color="lime", symbol="diamond",
                                line=dict(width=2, color="black")),
                    text=[f"3D:{_r}"] if show_ids.value else None,
                    textposition="top center", name="ours"), row=1, col=1)
            if _k == 1:
                for _cd in decision["rows"]:
                    _ci = _cd["cand_3d"]
                    if _ci not in _cands:
                        continue
                    _x, _y = _cands[_ci]
                    _v = _cd["verdict"]
                    _col = ("lime" if _v == "WINNER"
                            else "red" if _v.startswith("stolen") else "gray")
                    _fig.add_trace(go.Scatter(
                        x=[_x], y=[_y],
                        mode="markers+text" if show_ids.value else "markers",
                        marker=dict(size=11, color=_col,
                                    line=dict(width=2, color="black")),
                        text=[f"{_ci}"] if show_ids.value else None,
                        textposition="top center",
                        name=_v), row=1, col=2)
            _xa = "x" if _k == 0 else "x2"
            _fig.update_xaxes(range=[_x0, _x1], row=1, col=_k + 1)
            _fig.update_yaxes(range=[_y1, _y0], row=1, col=_k + 1, scaleanchor=_xa)
    else:
        _fig.add_annotation(text=decision["note"], x=0.5, y=0.5, showarrow=False)
    _fig.update_layout(height=400, showlegend=False,
                       title_text=f"decision cam {_dc + 1}: left = ours at f, "
                                  "right = choice set at f+1 (green=winner, "
                                  "red=stolen by another track, gray=free)")
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    Green diamond out of place, or the dashed path jumping to a stranger?
    That is the link to interrogate in `notebooks/two_phase_link_lab.py`.
    """)
    return


if __name__ == "__main__":
    app.run()
