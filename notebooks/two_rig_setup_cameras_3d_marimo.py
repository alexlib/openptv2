"""Two-rig setup: the cameras before and after self-calibration, with the plates and the longest trajectories, in 3D.

Both rigs are drawn in one frame: rig 1-4's world, moved into the test section (the datum dot is on the axis, 615 mm
above the floor: y - 1175 mm). Rig 5-8 is mapped into rig 1-4's world with the rig-joining map measured from bubbles
both rigs see (bench/rig_join.py writes it as JSON), one map per calibration.

Inputs (command line or the text fields):
  --rig1 / --rig2   the parameter YAML of each rig (its folder holds cal/ and the new calibration folder)
  --new             the new calibration folder's name (default cal_selfcal_bubbles)
  --join-old / --join-new   rig-joining JSON for the old / the new cameras (optional)
  --traj1 / --traj2 a run folder (res/run.zarr) per rig whose longest trajectories are drawn (optional)

Open with:
  uv run marimo edit notebooks/two_rig_setup_cameras_3d_marimo.py -- --rig1 <YAML 1-4> --rig2 <YAML 5-8> ...
"""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")


@app.cell
def imports():
    import contextlib
    import copy
    import io
    import json
    import sys
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "plate_rigs"))
    import reconstruct_plates_barrel as rp

    return Path, contextlib, copy, go, io, json, mo, np, rp


@app.cell(hide_code=True)
def intro(mo):
    mo.md(r"""
    # Two-rig setup: cameras before and after self-calibration

    **Hollow diamonds: the plate calibration (`cal/`). Filled: self-calibrated on long bubble tracks.** The lines show
    each camera's viewing direction. The table below the plot gives how far every camera moved and how much lens
    distortion the new cameras have at the sensor corner; on the 7 m scale of the plot the moves are too small to see.
    Orange = cameras 1-4, blue = cameras 5-8. Plates are triangulated with the calibration chosen in *plates with*;
    trajectories are drawn as the run stored them.
    """)


@app.cell
def inputs(mo):
    _a = mo.cli_args()
    rig1 = mo.ui.text(value=str(_a.get("rig1", "")), label="cameras 1-4: parameters YAML", full_width=True)
    rig2 = mo.ui.text(value=str(_a.get("rig2", "")), label="cameras 5-8: parameters YAML", full_width=True)
    new_name = mo.ui.text(value=str(_a.get("new", "cal_selfcal_bubbles")), label="new calibration folder")
    join_old = mo.ui.text(value=str(_a.get("join-old", "")), label="rig join, old cameras (JSON)", full_width=True)
    join_new = mo.ui.text(value=str(_a.get("join-new", "")), label="rig join, new cameras (JSON)", full_width=True)
    traj1 = mo.ui.text(value=str(_a.get("traj1", "")), label="trajectories, rig 1-4 (run folder)", full_width=True)
    traj2 = mo.ui.text(value=str(_a.get("traj2", "")), label="trajectories, rig 5-8 (run folder)", full_width=True)
    mo.vstack([rig1, rig2, new_name, join_old, join_new, traj1, traj2])
    return join_new, join_old, new_name, rig1, rig2, traj1, traj2


@app.cell
def load_cameras(Path, contextlib, copy, io, mo, new_name, np, rig1, rig2):
    mo.stop(not (rig1.value and rig2.value), mo.md("*Give the parameter YAML of both rigs above.*"))
    from openptv2.algorithms.calibration import Calibration
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.loco import pixels_to_flat
    from openptv2.pipeline.ptv import py_start_proc_c

    def _cams(folder, names):
        out = []
        for nm in names:
            c = Calibration()
            c.from_file(str(folder / nm), str(folder / nm.replace(".ori", ".addpar")))
            out.append(c)
        return out

    def _corner_shift_px(cal, cpar):
        """Image shift (px) that the lens terms cause at the four sensor corners (largest)."""
        plain = copy.deepcopy(cal)
        plain.set_radial_distortion(np.zeros(3))
        plain.set_decentering(np.zeros(2))
        px = np.array([[0, 0], [cpar.imx, 0], [0, cpar.imy], [cpar.imx, cpar.imy]], float)
        d = pixels_to_flat(px, cal, cpar) - pixels_to_flat(px, plain, cpar)
        return float(np.linalg.norm(d, axis=1).max() / cpar.pix_x)

    rigs = {}
    for _name, _yaml in (("1-4", rig1.value), ("5-8", rig2.value)):
        _y = Path(_yaml).expanduser().resolve()
        _pm = ParameterManager()
        with contextlib.redirect_stdout(io.StringIO()):
            _pm.from_yaml(_y)
            _cpar, *_rest = py_start_proc_c(_pm)
        _names = [Path(p).name for p in _pm.parameters["cal_ori"]["img_ori"]][: _pm.num_cams]
        _old = _cams(_y.parent / "cal", _names)
        _newdir = _y.parent / new_name.value
        _new = _cams(_newdir, _names) if _newdir.exists() else None
        rigs[_name] = {
            "folder": _y.parent, "cpar": _cpar, "names": _names, "old": _old, "new": _new,
            "numbers": [int("".join(ch for ch in n.split(".")[0] if ch.isdigit())) for n in _names],
            "corner_px": [_corner_shift_px(c, _cpar) for c in _new] if _new else None,
        }
    mo.md("  \n".join(f"**rig {k}**: {r['folder'].name}, cameras {r['numbers']}, new calibration "
                      f"{'found' if r['new'] else 'NOT found'}" for k, r in rigs.items()))
    return (rigs,)


@app.cell
def joins(Path, join_new, join_old, json, mo, np):
    def _read(path):
        if not path:
            return None
        d = json.loads(Path(path).expanduser().read_text())
        m = d.get("free", d)
        return np.asarray(m["matrix"], float), np.asarray(m["shift_mm"], float)

    rig_maps = {"old": _read(join_old.value), "new": _read(join_new.value)}
    _miss = [k for k, v in rig_maps.items() if v is None]
    mo.md(f"*No rig-joining map for the {' and '.join(_miss)} cameras: rig 5-8 is drawn in its own world there.*"
          if _miss else "Rig 5-8 is mapped into rig 1-4's world with the measured map of each calibration.")
    return (rig_maps,)


@app.cell
def geometry(np, rig_maps, rigs, rp):
    Y_SHIFT = rp.Y_DATUM_BARREL  # rig 1-4 world -> test section (mm)

    def to_section(p, rig, which):
        """(n, 3) mm in a rig's world -> test-section frame."""
        p = np.asarray(p, float)
        if rig == "5-8" and rig_maps[which] is not None:
            rot, t = rig_maps[which]
            p = p @ rot.T + t
        return p + np.array([0.0, Y_SHIFT, 0.0])

    def cam_rows(rig, which):
        """Camera centres and viewing directions (test-section frame) of one calibration."""
        cals = rigs[rig][which]
        pos = np.array([c.get_pos() for c in cals], float)
        look = np.array([np.asarray(c.get_rotation_matrix()) @ [0.0, 0.0, -1.0] for c in cals])
        if rig == "5-8" and rig_maps[which] is not None:
            look = look @ rig_maps[which][0].T
        return to_section(pos, rig, which), look

    return cam_rows, to_section


@app.cell
def plates(mo, np, rigs, rp, to_section):
    def _plates(rig, which):
        d = rigs[rig]
        _cals, views = rp.load_rig(d["folder"], d["numbers"])
        cals = d[which]
        cpar = rp.cpar_for(len(cals))
        out = []
        for fr in sorted({f for (_, f) in views}):
            r = rp.triangulate(fr, cals, views, cpar)
            if r is None:
                continue
            P, ids = r
            c, n = rp.plane_fit(P)
            out.append({"frame": fr, "P": to_section(P, rig, which), "ids": ids,
                        "rms": float(np.sqrt((((P - c) @ n) ** 2).mean()))})
        return out

    with mo.status.spinner("Triangulating the plate views with both calibrations..."):
        plate_sets = {(r, w): _plates(r, w) for r in rigs for w in ("old", "new") if rigs[r][w] is not None}
    return (plate_sets,)


@app.cell
def trajectories(Path, mo, np, traj1, traj2):
    from openptv2.storage.linkage_arrays import read_linkage_arrays

    def _longest(run):
        if not run:
            return None
        r = read_linkage_arrays(Path(run).expanduser() / "res" / "run.zarr")
        if r is None:
            return None
        tid, t, pos = r
        order = np.lexsort((t, tid))
        tid, t, pos = tid[order], t[order], pos[order] * 1000.0
        ids, start, count = np.unique(tid, return_index=True, return_counts=True)
        return {"tid": tid, "t": t, "pos": pos, "ids": ids, "start": start, "count": count}

    with mo.status.spinner("Reading trajectories..."):
        tracks = {"1-4": _longest(traj1.value), "5-8": _longest(traj2.value)}
    return (tracks,)


@app.cell
def controls(mo, plate_sets, tracks):
    rig_sel = mo.ui.multiselect(["1-4", "5-8"], value=["1-4", "5-8"], label="rigs")
    cam_sel = mo.ui.multiselect(["old", "new"], value=["old", "new"], label="cameras")
    plate_cal = mo.ui.dropdown(["old", "new", "(none)"], value="new", label="plates with")
    max_rms = mo.ui.slider(1, 30, value=5, step=0.5, label="hide plates with plane RMS above [mm]")
    _have = any(v is not None for v in tracks.values())
    n_traj = mo.ui.slider(0, 500, value=100 if _have else 0, step=10, label="longest trajectories per rig")
    traj_map = mo.ui.dropdown(["old", "new"], value="new", label="map rig 5-8 trajectories with")
    show_cyl = mo.ui.checkbox(True, label="test section")
    _n = {k: len(v) for k, v in plate_sets.items()}
    mo.vstack([mo.hstack([rig_sel, cam_sel, plate_cal, max_rms], justify="start", gap=2),
               mo.hstack([n_traj, traj_map, show_cyl], justify="start", gap=2)])
    return cam_sel, max_rms, n_traj, plate_cal, rig_sel, show_cyl, traj_map


@app.cell
def figure(
    cam_rows,
    cam_sel,
    go,
    max_rms,
    n_traj,
    np,
    plate_cal,
    plate_sets,
    rig_sel,
    rp,
    show_cyl,
    to_section,
    tracks,
    traj_map,
):
    COL = {"1-4": "#ff7f0e", "5-8": "#1f77b4"}
    fig = go.Figure()
    R, H = rp.R_WALL, rp.H_BARREL

    def _add(p, **kw):  # plotly (x, z, y): the vertical on screen is +Y
        fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 2], z=p[:, 1], **kw))

    if show_cyl.value:
        _th = np.linspace(0, 2 * np.pi, 200)
        for _y in (-H / 2, H / 2):
            _add(np.c_[R * np.cos(_th), np.full_like(_th, _y), R * np.sin(_th)], mode="lines",
                 line=dict(color="black", width=2), hoverinfo="skip", showlegend=False)
    for _rig in rig_sel.value:
        if plate_cal.value != "(none)" and (_rig, plate_cal.value) in plate_sets:
            _keep = [p for p in plate_sets[_rig, plate_cal.value] if p["rms"] <= max_rms.value]
            if _keep:
                _P = np.vstack([p["P"] for p in _keep])
                _txt = [f"rig {_rig} plate {p['frame']} id {i} (plane rms {p['rms']:.2f} mm)" for p in _keep
                       for i in p["ids"]]
                _add(_P, mode="markers", marker=dict(size=2, color=COL[_rig], opacity=0.45), text=_txt,
                     hoverinfo="text", name=f"plates {_rig} ({plate_cal.value} cameras, {len(_keep)})")
        _tr = tracks.get(_rig)
        if _tr is not None and n_traj.value:
            _best = np.argsort(_tr["count"])[::-1][: n_traj.value]
            _xs = []
            for _k in _best:
                _s, _c = _tr["start"][_k], _tr["count"][_k]
                _xs.append(to_section(_tr["pos"][_s:_s + _c], _rig, traj_map.value))
                _xs.append(np.full((1, 3), np.nan))
            _P = np.vstack(_xs)
            _add(_P, mode="lines", line=dict(color=COL[_rig], width=2), opacity=0.7, hoverinfo="skip",
                 name=f"{len(_best)} longest tracks {_rig} ({int(_tr['count'][_best].min())}+ frames)")
        for _which in cam_sel.value:
            try:
                _C, _look = cam_rows(_rig, _which)
            except (TypeError, KeyError):
                continue
            _new = _which == "new"
            _add(_C, mode="markers+text", text=[f"c{i}" for i in range(1, len(_C) + 1)] if _new else None,
                 textposition="top center", name=f"cameras {_rig} ({_which})",
                 marker=dict(size=8 if _new else 10, symbol="diamond", color=COL[_rig] if _new else "white",
                             line=dict(color=COL[_rig] if not _new else "black", width=2)))
            for _c, _v in zip(_C, _look):
                _add(np.vstack([_c, _c + 900 * _v]), mode="lines", hoverinfo="skip", showlegend=False,
                     line=dict(color=COL[_rig], width=4 if _new else 2, dash="solid" if _new else "dot"))
    fig.update_layout(
        height=780, margin=dict(l=0, r=0, t=0, b=0), legend=dict(x=0.01, y=0.99),
        scene=dict(xaxis=dict(title="X [mm]", range=[-R, R]), yaxis=dict(title="Z [mm]", range=[-R, R]),
                   zaxis=dict(title="Y up [mm]", range=[-H / 2, H / 2]), aspectmode="manual",
                   aspectratio=dict(x=1, y=1, z=H / (2 * R)), camera=dict(eye=dict(x=1.1, y=-1.5, z=0.8))),
    )
    fig


@app.cell
def camera_table(cam_rows, mo, np, rig_maps, rigs):
    def _turn_mrad(rig, a, b):
        """Angle (mrad) between a camera's two orientations, both in the frame the plot shows."""
        def _rot(which, cal):
            m = np.asarray(cal.get_rotation_matrix(), float)
            if rig == "5-8" and rig_maps[which] is not None:
                m = rig_maps[which][0] @ m
            return m
        ra, rb = _rot("old", a), _rot("new", b)
        return 1e3 * float(np.arccos(np.clip((np.trace(ra.T @ rb) - 1) / 2, -1, 1)))

    _rows = []
    for _rig, _d in rigs.items():
        if _d["new"] is None:
            continue
        _c0, _ = cam_rows(_rig, "old")
        _c1, _ = cam_rows(_rig, "new")
        for _i, (_o, _n) in enumerate(zip(_d["old"], _d["new"])):
            _rows.append({
                "rig": _rig, "camera": _d["numbers"][_i],
                "moved_mm": round(float(np.linalg.norm(_c1[_i] - _c0[_i])), 1),
                "turned_mrad": round(_turn_mrad(_rig, _o, _n), 2),
                "focal_length_mm": f"{_o.int_par.cc:.3f} -> {_n.int_par.cc:.3f}",
                "principal_point_px": round(float(np.linalg.norm(np.subtract(_n.get_primary_point()[:2],
                                                                            _o.get_primary_point()[:2])))
                                            / _d["cpar"].pix_x, 2),
                "lens_at_corner_px": round(_d["corner_px"][_i], 1),
            })
    mo.vstack([mo.md("## How the cameras changed, in the frame the plot shows (rig 5-8 through each calibration's rig "
                     "join). Lens shift at the sensor corner: neither bubbles nor plates reach the extreme corners, so "
                     "there it is extrapolated."), mo.ui.table(_rows)])


@app.cell
def plate_table(mo, np, plate_sets):
    _rows = []
    for (_rig, _which), _ps in sorted(plate_sets.items()):
        _r = np.array([p["rms"] for p in _ps])
        _rows.append({"rig": _rig, "cameras": _which, "plates": len(_ps), "plane rms p50 mm": round(float(np.median(_r)), 2),
                      "p90": round(float(np.percentile(_r, 90)), 2), "under 1 mm": int((_r < 1).sum())})
    mo.vstack([mo.md("## Plate flatness with each calibration (every labelled plate view)"), mo.ui.table(_rows)])


if __name__ == "__main__":
    app.run()
