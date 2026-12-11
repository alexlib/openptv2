import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # How calibration works in OpenPTV2

        A calibration answers one question for each camera: **where is the camera,
        which way is it looking, and how does its lens bend the light?** Everything
        else in OpenPTV2 — matching particles between cameras, triangulating them
        in 3D, tracking them — trusts those answers.

        A calibration is stored in two small text files per camera:

        - `camN.tif.ori` — camera position (`x0 y0 z0`, mm), orientation angles,
          principal point (`xh yh`, mm) and camera constant `cc` (focal length, mm)
        - `camN.tif.addpar` — lens distortion (`k1 k2 k3 p1 p2`), scale/shear

        This notebook builds a *synthetic* camera whose true calibration we know,
        generates perfect dot measurements from it, then forgets the truth and
        recovers the calibration from the dots — the same maths the real
        calibration paths use, with no images and no files involved.

        ```bash
        uv run --extra viz marimo edit notebooks/calibration_explained.py
        ```

        Companion reading: the
        [course page 3](../docs/course/03-cameras.md) (what the files contain),
        [Calibration best practices](../docs/calibration_best_practices.md) (workflow),
        and [course page 8](../docs/course/08-calibration.md) (checking a calibration).
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import copy

    import numpy as np

    from openptv2.algorithms.imgcoord import img_coord
    from openptv2.algorithms.orientation import full_calibration
    from openptv2.algorithms.parameters import ControlPar, MmNp
    from openptv2.algorithms.tracking_frame_buf import Target
    from openptv2.algorithms.trafo import metric_to_pixel
    from openptv2.calibration_seed import seed_from_lookat

    # One camera: 1280x1024 px, 12 um pixels, at (80, 30, -500) mm looking at
    # the origin, 60 mm lens. Air only (n1=n2=n3=1) for this first example.
    cpar = ControlPar(
        num_cams=1,
        img_base_name=[""],
        cal_img_base_name=[""],
        allCam_flag=0,
        hp_flag=1,
        chfield=0,
        tiff_flag=1,
        pix_x=0.012,
        pix_y=0.012,
        imx=1280,
        imy=1024,
        mm=MmNp(n1=1.0, n2=[1.0], d=[0.0], n3=1.0),
    )
    truth = seed_from_lookat(
        position=np.array([80.0, 30.0, -500.0]),
        target=np.zeros(3),
        focal_mm=60.0,
    )

    # A 3D grid of calibration dots filling the volume.
    _gx, _gy, _gz = np.meshgrid(
        np.linspace(-45, 45, 9), np.linspace(-35, 35, 8), np.linspace(-40, 40, 5),
        indexing="ij",
    )
    ref_pts = np.column_stack([_gx.ravel(), _gy.ravel(), _gz.ravel()])

    def project_all(cal):
        """Project every grid point to pixels with a given calibration."""
        uv = []
        for p in ref_pts:
            xm, ym = img_coord(p, cal, cpar.mm)
            uv.append(metric_to_pixel(xm, ym, cpar.imx, cpar.imy, cpar.pix_x, cpar.pix_y, cpar.chfield))
        return np.array(uv)

    def rms_px(uv_a, uv_b):
        return float(np.sqrt(np.mean(np.sum((uv_a - uv_b) ** 2, axis=1))))

    uv_true = project_all(truth)
    inside = (
        (uv_true[:, 0] > 20) & (uv_true[:, 0] < 1260)
        & (uv_true[:, 1] > 20) & (uv_true[:, 1] < 1004)
    )
    ref_pts = ref_pts[inside]
    uv_true = uv_true[inside]
    # project_all closes over ref_pts; rebuild it on the filtered set
    def project_all(cal):
        uv = []
        for p in ref_pts:
            xm, ym = img_coord(p, cal, cpar.mm)
            uv.append(metric_to_pixel(xm, ym, cpar.imx, cpar.imy, cpar.pix_x, cpar.pix_y, cpar.chfield))
        return np.array(uv)

    return (
        Target,
        copy,
        cpar,
        full_calibration,
        metric_to_pixel,
        np,
        project_all,
        ref_pts,
        rms_px,
        seed_from_lookat,
        truth,
        uv_true,
    )


@app.cell(hide_code=True)
def _(mo, ref_pts, rms_px, truth, uv_true):
    mo.md(
        rf"""
        ## Step 1 — measurements from the true camera

        {len(ref_pts)} grid dots, projected with the true calibration.
        Comparing the projection with itself must give **0.00 px** — the sanity
        check every calibration algorithm in this notebook relies on:

        **RMS(truth vs truth) = {rms_px(uv_true, uv_true):.2f} px**, and the true
        camera sits at position `{truth.get_pos()}`, `cc = {truth.int_par.cc:.1f}` mm.
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Step 2 — forget the truth, keep a rough guess

        Real calibration never starts from nothing: you start from a rough guess
        (a tape-measure position and the lens marking, the 4 clicked points on a
        calibration body, or an imported calibration) and let the dots correct it.
        Here the guess is the truth moved by (15, −10, 20) mm and rotated a little.
        Its projections miss the measured dots by a lot — that miss is the signal
        the fit will minimise.
        """
    )
    return (mo,)


@app.cell(hide_code=True)
def _(mo, np, ref_pts, truth):
    mo.md(
        r"""
        ## Picture: the camera and the grid in 3D

        Drag to rotate. The dots are the calibration grid, the marker is the
        camera centre, and the pyramid is its field of view (the frustum
        through the image corners). Almost everything in calibration is
        geometry of this picture: where the camera sits, which way it looks,
        and where the image plane cuts the rays.
        """
    )
    return (mo,)


@app.cell
def _(np, ref_pts, truth):
    import plotly.graph_objects as go

    _C = truth.get_pos()
    _dm = np.asarray(truth.ext_par.dm, float)
    _view = -_dm[:, 2]
    _right, _up = _dm[:, 0], _dm[:, 1]
    _d = 350.0
    _centre = _C + _view * _d
    _hw = (1280 * 0.012 / 2) * (_d / truth.int_par.cc)
    _hh = (1024 * 0.012 / 2) * (_d / truth.int_par.cc)
    _corners = np.array(
        [
            _centre - _right * _hw - _up * _hh,
            _centre + _right * _hw - _up * _hh,
            _centre + _right * _hw + _up * _hh,
            _centre - _right * _hw + _up * _hh,
        ]
    )
    _fig = go.Figure()
    _fig.add_trace(
        go.Scatter3d(
            x=ref_pts[:, 0], y=ref_pts[:, 1], z=ref_pts[:, 2],
            mode="markers", marker={"size": 2.5, "color": "#4C78A8"},
            name="calibration dots",
        )
    )
    _fig.add_trace(
        go.Scatter3d(
            x=[_C[0]], y=[_C[1]], z=[_C[2]], mode="markers",
            marker={"size": 7, "color": "red", "symbol": "diamond"},
            name="camera centre",
        )
    )
    for _i in range(4):
        _a = _corners[_i]
        _b = _corners[(_i + 1) % 4]
        _fig.add_trace(
            go.Scatter3d(
                x=[_C[0], _a[0], _b[0]], y=[_C[1], _a[1], _b[1]], z=[_C[2], _a[2], _b[2]],
                mode="lines", line={"color": "rgba(220,60,60,0.55)", "width": 2},
                showlegend=False,
            )
        )
    _fig.add_trace(
        go.Scatter3d(
            x=[0], y=[0], z=[0], mode="markers",
            marker={"size": 6, "color": "black"},
            name="origin (look-at target)",
        )
    )
    _fig.update_layout(
        height=520,
        scene={
            "xaxis_title": "X (mm)", "yaxis_title": "Y (mm)", "zaxis_title": "Z (mm)",
            "aspectmode": "data",
        },
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        title="Camera, field of view, and calibration grid (drag to rotate)",
    )
    _fig
    return (go,)


@app.cell
def _(copy, np, project_all, rms_px, truth, uv_true):
    guess = copy.deepcopy(truth)
    guess.set_pos(guess.get_pos() + np.array([15.0, -10.0, 20.0]))
    guess.set_angles(guess.get_angles() + np.array([0.02, -0.015, 0.01]))
    rms_guess = rms_px(project_all(guess), uv_true)
    return guess, rms_guess


@app.cell(hide_code=True)
def _(guess, mo, rms_guess):
    _pos = guess.get_pos()
    mo.md(
        rf"""
        The guessed camera at `{_pos}` reprojects the dots with
        **RMS = {rms_guess:.2f} px**. Now fit it.
        """
    )
    return


@app.cell
def _(Target, copy, cpar, full_calibration, guess, np, ref_pts, truth, uv_true):
    # Target list in the shape full_calibration expects
    targets = []
    for _i, (_x, _y) in enumerate(uv_true):
        _t = Target()
        _t.pnr = _i
        _t.x = float(_x)
        _t.y = float(_y)
        targets.append(_t)

    fitted = copy.deepcopy(guess)
    residuals, _, _ = full_calibration(
        fitted, ref_pts, targets, cpar, flags=["cc", "xh", "yh"]
    )
    rms_fitted = float(np.sqrt(np.mean(residuals[:, 0] ** 2 + residuals[:, 1] ** 2)))
    pos_err = float(np.linalg.norm(fitted.get_pos() - truth.get_pos()))
    return fitted, pos_err, rms_fitted


@app.cell(hide_code=True)
def _(mo, pos_err, rms_fitted, rms_guess):
    mo.md(
        rf"""
        ## Step 3 — bundle adjustment recovers the camera

        `full_calibration` nudges position, angles, principal point and `cc`
        until the reprojected dots sit on the measured dots:

        - RMS: **{rms_guess:.2f} px → {rms_fitted:.4f} px**
        - camera position error: **{pos_err:.4f} mm** (it started ~27 mm out)

        This is the same fitting core used by the classic calblock path, the
        headless auto-calibration, and (in joint form) the plate bundle and
        tracer self-calibration. What differs between those paths is only
        *where the dots come from* and *which parameters are allowed to move*.
        """
    )
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Picture: detected dots vs reprojected dots in the image

        Left: the guessed camera's projections (red rings) miss the detected
        dots (black) by hundreds of pixels. Right: after fitting, the
        projections (green) sit on the detections. This overlay — red inside
        green — is the picture to inspect on real data, per camera.
        """
    )
    return (mo,)


@app.cell
def _(fitted, guess, mo, np, project_all, rms_px, uv_true):
    import matplotlib.pyplot as plt

    _uv_guess = project_all(guess)
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for _ax, _cal, _title in (
        (_axes[0], guess, "rough guess"),
        (_axes[1], fitted, "after fitting"),
    ):
        _uv = project_all(_cal)
        _ax.scatter(uv_true[:, 0], uv_true[:, 1], s=10, c="black", label="detected")
        _ax.scatter(
            _uv[:, 0], _uv[:, 1], s=26, facecolors="none",
            edgecolors="red" if _cal is guess else "green", label="reprojected",
        )
        _ax.set_title(f"{_title}: RMS {rms_px(_uv, uv_true):.2f} px")
        _ax.set_xlim(0, 1280)
        _ax.set_ylim(1024, 0)
        _ax.set_xlabel("pixel u")
        _ax.set_aspect("equal")
    _axes[0].set_ylabel("pixel v")
    _axes[0].legend(markerscale=2, fontsize=8)
    _fig.tight_layout()
    _fig
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Step 4 — lens distortion, and why RMS alone can lie

        A real lens bends rays, more near the edges. Give the true camera a
        radial distortion (`k1`) and fit it *without* distortion terms: over
        this narrow field, a focal-length/pose change absorbs almost all of
        the bending, so the RMS looks deceptively fine — while the recovered
        `cc` is wrong. That degeneracy is why calibration dots must span the
        whole sensor and the whole volume, why the auto-calibration tries a
        ladder of distortion flag sets, and why fitting distortion from a
        *single plane* is dangerous: on one plane, distortion, focal length
        and tilt are confounded.
        """
    )
    return (mo,)


@app.cell
def _(Target, copy, cpar, full_calibration, guess, np, project_all, ref_pts, rms_px, seed_from_lookat):
    # a closer, wider camera for this cell so the distortion is not absorbable
    # by a focal-length change alone over a narrow field
    distorted_truth = seed_from_lookat(
        position=np.array([40.0, 15.0, -220.0]), target=np.zeros(3), focal_mm=35.0
    )
    distorted_truth.set_radial_distortion(np.array([-1e-3, 0.0, 0.0]))
    uv_dist = project_all(distorted_truth)

    targets_d = []
    for _i, (_x, _y) in enumerate(uv_dist):
        _t = Target()
        _t.pnr = _i
        _t.x = float(_x)
        _t.y = float(_y)
        targets_d.append(_t)

    def _fit(flags):
        # start from the exact pose/focal length; only distortion is unknown
        cal = seed_from_lookat(
            position=np.array([40.0, 15.0, -220.0]), target=np.zeros(3), focal_mm=35.0
        )
        cal.set_radial_distortion(np.array([0.0, 0.0, 0.0]))
        res, _, _ = full_calibration(cal, ref_pts, targets_d, cpar, flags=flags)
        rms = float(np.sqrt(np.mean(res[:, 0] ** 2 + res[:, 1] ** 2)))
        return rms, float(cal.int_par.cc)

    rms_no_dist, cc_no_dist = _fit(["cc", "xh", "yh"])
    rms_with_dist, cc_with_dist = _fit(["cc", "xh", "yh", "k1", "k2"])
    return distorted_truth, rms_no_dist, rms_with_dist, cc_no_dist, cc_with_dist


@app.cell(hide_code=True)
def _(cc_no_dist, cc_with_dist, mo, rms_no_dist, rms_with_dist):
    mo.md(
        rf"""
        Fitting the distorted dots (true `cc = 35.0` mm):

        - position/focal only: **RMS = {rms_no_dist:.3f} px**, but `cc` drifts to
          **{cc_no_dist:.3f} mm** to absorb the bending
        - plus `k1, k2`: **RMS = {rms_with_dist:.6f} px**, `cc` back at
          **{cc_with_dist:.3f} mm**

        Both RMS values look "fine" — that is the trap. Over a wider field the
        no-distortion fit's residuals grow rapidly towards the edges, and its
        wrong `cc` puts the camera position wrong by roughly
        *distance × relative cc error*. The distortion terms land in `.addpar`
        and are only trustworthy over the region the calibration dots cover.
        """
    )
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Picture: what radial distortion does to a straight grid

        Grey: a perfect grid on the sensor. Red: the same grid after the
        `k1` bending used above. Straight world lines image as curves,
        increasingly towards the corners — the pattern the `.addpar` terms
        describe, and the reason calibration dots must reach the corners
        if the corners are going to be trusted.
        """
    )
    return (mo,)


@app.cell
def _(cpar, distorted_truth, np, plt):
    _k1 = float(distorted_truth.added_par.k1)
    _hw, _hh = cpar.imx * cpar.pix_x / 2, cpar.imy * cpar.pix_y / 2
    _lines = []
    for _x in np.linspace(-_hw, _hw, 13):
        _lines.append(np.column_stack([np.full(60, _x), np.linspace(-_hh, _hh, 60)]))
    for _y in np.linspace(-_hh, _hh, 11):
        _lines.append(np.column_stack([np.linspace(-_hw, _hw, 60), np.full(60, _y)]))

    def _distort(pts):
        _r2 = np.sum(pts**2, axis=1)
        return pts * (1 + _k1 * _r2)[:, None]

    _fig, _ax = plt.subplots(figsize=(7.5, 6))
    for _pts in _lines:
        _ax.plot(_pts[:, 0] / cpar.pix_x + cpar.imx / 2, _pts[:, 1] / cpar.pix_y + cpar.imy / 2,
                 color="0.7", lw=0.8)
        _d = _distort(_pts)
        _ax.plot(_d[:, 0] / cpar.pix_x + cpar.imx / 2, _d[:, 1] / cpar.pix_y + cpar.imy / 2,
                 color="red", lw=0.8)
    _ax.set_xlim(0, cpar.imx)
    _ax.set_ylim(cpar.imy, 0)
    _ax.set_aspect("equal")
    _ax.set_xlabel("pixel u")
    _ax.set_ylabel("pixel v")
    _ax.set_title(f"ideal grid (grey) vs k1={_k1:g} distortion (red)")
    _fig.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Step 5 — refraction: the part OpenCV-style models don't have

        If the cameras look through a glass window into water, the rays bend at
        both interfaces (`mmp_n1` air, `mmp_n2` glass, `mmp_n3` water, plus the
        glass thickness and normal vector in the `.ori`). Everything above —
        seeding, bundle adjustment, self-calibration — uses that same
        multimedia ray model, which is why OpenPTV2 calibrations are physical
        camera positions in millimetres rather than per-camera polynomials.

        Two consequences worth remembering:

        - Calibrate through the same medium you will measure in, or import
          points/refit — switching refractive indices on afterwards
          double-counts bending already absorbed into the distortion terms.
        - The glass-interface tilt term (`interf` flag) exists for tilted
          windows and splitter rigs whose keystone a Brown model cannot express.

        See [Cameras on both sides of a water cell](../docs/recipes/water-cell-two-sides.md)
        and the [calibration consistency](../docs/calibration-consistency.md) page.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    depth_slider = mo.ui.slider(
        start=20, stop=150, step=5, value=80,
        label="Point depth beyond the glass (mm)",
    )
    height_slider = mo.ui.slider(
        start=0, stop=60, step=5, value=35,
        label="Point height above the axis (mm)",
    )
    glass_slider = mo.ui.slider(
        start=2, stop=20, step=1, value=10,
        label="Glass thickness (mm)",
    )
    mo.vstack(
        [
            mo.md(
                "**Try it:** move the sliders — the ray from the point (in water, "
                "n=1.33) bends at the glass (n=1.49) and again into air (n=1.0) "
                "to reach the camera. The dashed line is the straight ray you "
                "would get with no glass and no water; the orange cross is where "
                "the point *appears* to be along that straight line."
            ),
            depth_slider,
            height_slider,
            glass_slider,
        ]
    )
    return depth_slider, glass_slider, height_slider


@app.cell
def _(depth_slider, glass_slider, height_slider, np, plt):
    from matplotlib.patches import Rectangle
    from scipy.optimize import brentq

    depth = float(depth_slider.value)
    h = float(height_slider.value)
    t = float(glass_slider.value)
    nw, ng, na = 1.33, 1.49, 1.0
    x_near = 100.0
    x_far = x_near + t
    P = np.array([x_far + depth, h])
    C = np.array([0.0, 0.0])

    def _heights(theta):
        y1 = h - depth * np.tan(theta)
        tg = np.arcsin(min(1.0, (nw / ng) * np.sin(theta)))
        y2 = y1 - t * np.tan(tg)
        ta = np.arcsin(min(1.0, (nw / na) * np.sin(theta)))
        return y1, y2, ta

    def _miss(theta):
        _y1, y2, ta = _heights(theta)
        return y2 - x_near * np.tan(ta)

    theta = brentq(_miss, 0.0, 0.95 * np.arcsin(na / nw)) if h > 0 else 0.0
    y1, y2, _ta = _heights(theta)
    E1 = np.array([x_far, y1])
    E2 = np.array([x_near, y2])
    y_app = y2 * (P[0] / x_near)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.add_patch(Rectangle((x_far, -60), depth + 40, 260, facecolor="#dceefb", zorder=0))
    ax.add_patch(
        Rectangle((x_near, -60), t, 260, facecolor="0.88", hatch="///",
                  edgecolor="0.55", zorder=0)
    )
    ax.text(x_far + depth * 0.55, -38, "water\nn = 1.33", ha="center", fontsize=10)
    ax.text(x_near + t / 2, max(h, y_app) * 1.25 + 14, "glass\n1.49", ha="center", fontsize=9)
    ax.text(18, -38, "air\nn = 1.0", ha="center", fontsize=10)
    ax.plot([P[0], E1[0], E2[0], C[0]], [P[1], E1[1], E2[1], C[1]],
            color="#2060a0", lw=2.5, marker="o", ms=4, label="actual ray (refracted)")
    ax.plot([C[0], P[0]], [C[1], P[1]], color="0.45", ls="--", lw=1.4,
            label="straight ray (no glass/water)")
    ax.scatter([P[0]], [P[1]], s=90, color="#2060a0", zorder=5)
    ax.scatter([P[0]], [y_app], s=110, marker="x", color="#e06c00", zorder=5)
    ax.plot([P[0], P[0]], [y_app, P[1]], color="#e06c00", ls=":", lw=1.2)
    ax.scatter([C[0]], [C[1]], s=160, marker=">", color="red", zorder=5)
    ax.annotate("camera", (C[0], C[1]), textcoords="offset points", xytext=(6, 8), fontsize=10)
    ax.annotate("true point", (P[0], P[1]), textcoords="offset points", xytext=(-58, 8), fontsize=10)
    ax.annotate("apparent point", (P[0], y_app), textcoords="offset points",
                xytext=(-92, -16), fontsize=10, color="#e06c00")
    ax.set_xlim(-25, P[0] + 30)
    _ymax = max(h, y_app) * 1.3 + 12
    ax.set_ylim(-50, _ymax)
    ax.set_aspect("equal")
    ax.set_xlabel("distance from camera along the axis (mm)")
    ax.set_ylabel("height above the axis (mm)")
    ax.set_title(
        f"Refraction through a {t:.0f} mm glass plate: true height {h:.0f} mm "
        f"appears at {y_app:.1f} mm "
        f"(at {depth:.0f} mm beyond the glass)"
    )
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig
    return (brentq,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## How to check a real calibration

        RMS per camera is necessary but not sufficient: four cameras can each
        fit their own image and still disagree about where a particle is.
        Use all three checks (course page 8 develops them):

        1. **Per-camera RMS** — reprojected calibration dots vs detected dots
           (aim below ~1–2 px; overlays should show red inside green).
        2. **Cross-camera RCM** — do rays from different cameras actually meet
           in 3D at the same dot? Target median below ~0.1 mm.
        3. **Leave-one-camera-out jump** — a particle seen by 4 cameras vs by 3
           must give the same position; if it jumps, tracks will jump.

        ## Where to go next

        - [Course page 3](../docs/course/03-cameras.md) — the camera files in detail
        - [One rig, a target with known 3D points](../docs/recipes/calibration-known-target.md) — the classic path on real data
        - [Calibration best practices](../docs/calibration_best_practices.md) — coarse-to-fine search, flag selection, RCM targets
        - Coming from MyPTV / proPTV / pyOpenLPT? The
          [translation guides](../docs/recipes/openptv2-for-myptv-users.md) import
          those calibrations into `.ori`/`.addpar` form.
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
