# ruff: noqa: E501
"""Parameter converters from YAML dict to algorithm dataclasses.

This module is the SINGLE PLACE for converting YAML parameters (with key variations)
to Python algorithm dataclasses.

Design principles (the rule of openptv2.config.parameter_models):
1. A key in a section's ``run_requires`` must be in the YAML -> ValueError naming it
2. Any other key's default comes from the parameter model, never from here
3. All key variations handled here (criteria/volume, X_lay/x_lay)

Usage:
    from openptv2.algorithms.parameter_converters import (
        get_control_par, get_sequence_par, get_volume_par, get_track_par_tuple,
    )

    pm = experiment.pm
    params = pm.parameters

    cpar = get_control_par(params)
    vpar = get_volume_par(params)
    tpar = get_track_par_tuple(params)
    spar = get_sequence_par(params)
"""

import numpy as np

from openptv2.config.parameter_models import default, require

from .parameters import (
    CalibrationPar,
    ControlPar,
    ExaminePar,
    MultimediaPar,
    MultiPlanesPar,
    OrientPar,
    PftVersionPar,
    SequencePar,
    TargetPar,
    TrackParTuple,
    VolumePar,
)


def convert_optv_calibrations(cals):
    """Convert optv.Calibration objects to Python Calibration objects.

    This is needed when passing calibrations from the GUI (which uses optv.Calibration)
    to the Python Tracker (which uses algorithms.calibration.Calibration).

    Arguments:
        cals: List of optv.calibration.Calibration objects

    Returns:
        List of algorithms.calibration.Calibration objects
    """
    from openptv2.algorithms.calibration import (
        Calibration as PythonCalibration,
    )

    py_cals = []
    for cal in cals:
        try:
            ext_par = PythonCalibration._create_default_exterior()

            pos = cal.get_pos()
            angles = cal.get_angles()

            ext_par["x0"][()] = pos[0]
            ext_par["y0"][()] = pos[1]
            ext_par["z0"][()] = pos[2]
            ext_par["omega"][()] = angles[0]
            ext_par["phi"][()] = angles[1]
            ext_par["kappa"][()] = angles[2]

            from openptv2.algorithms.calibration import rotation_matrix

            rotation_matrix(ext_par)

            int_par = PythonCalibration._create_default_interior()
            prim_point = cal.get_primary_point()
            int_par.xh[()] = prim_point[0]
            int_par.yh[()] = prim_point[1]
            int_par.cc[()] = prim_point[2]

            glass_par = cal.get_glass_vec()

            rad_dist = cal.get_radial_distortion()
            decent = cal.get_decentering()
            affine = cal.get_affine()
            added_par = np.array(
                list(rad_dist) + list(decent) + list(affine), dtype=np.float64
            )

            py_cal = PythonCalibration(
                ext_par=ext_par,
                int_par=int_par,
                glass_par=glass_par,
                added_par=added_par,
            )
            py_cals.append(py_cal)
            print(
                f"[DEBUG] Converted cal {len(py_cals)}: pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"
            )

        except Exception as e:
            import traceback

            print(f"[DEBUG] Error converting calibration: {e}")
            traceback.print_exc()
            py_cals.append(PythonCalibration())

    return py_cals


def _get_section(yaml_params, *keys):
    """Get a section from YAML params, trying multiple key names.

    Example: _get_section(params, 'criteria', 'volume')
    """
    for key in keys:
        if key in yaml_params:
            return yaml_params[key] or {}
    return {}


def _section(yaml_params, section, *aliases):
    """The YAML section (or its older name) without the keys that are empty."""
    values = _get_section(yaml_params, section, *aliases)
    return {k: v for k, v in values.items() if v is not None}


def _option(values, section, key):
    """An optional key: the YAML's value, else the parameter model's default."""
    return values[key] if key in values else default(section, key)


# ============ Converters ============


def get_multimedia_par(yaml_params):
    """Get MultimediaPar from the ptv section (all four multimedia keys required)."""
    ptv = require("ptv", _section(yaml_params, "ptv"), ("mmp_n1", "mmp_n2", "mmp_n3", "mmp_d"))
    return MultimediaPar(n1=ptv["mmp_n1"], n2=[ptv["mmp_n2"]], d=[ptv["mmp_d"]], n3=ptv["mmp_n3"])


def get_control_par(yaml_params):
    """Get ControlPar from the ptv section."""
    ptv = require("ptv", _section(yaml_params, "ptv"),
                  ("imx", "imy", "pix_x", "pix_y", "hp_flag", "allcam_flag", "tiff_flag", "chfield"))
    num_cams = yaml_params.get("num_cams", 4)

    if "pair_flag" in ptv:
        pair_flag = ptv["pair_flag"]
    elif "use_pairs" in ptv:
        pair_flag = ptv["use_pairs"]
    else:
        pair_flag = _option(_section(yaml_params, "cal_ori"), "cal_ori", "pair_flag")

    cpar = ControlPar(
        num_cams=num_cams,
        imx=ptv["imx"],
        imy=ptv["imy"],
        pix_x=ptv["pix_x"],
        pix_y=ptv["pix_y"],
        hp_flag=1 if ptv["hp_flag"] else 0,
        all_cam_flag=1 if ptv["allcam_flag"] else 0,
        pair_flag=1 if pair_flag else 0,
        tiff_flag=1 if ptv["tiff_flag"] else 0,
        chfield=ptv["chfield"],
    )
    cpar.mm = get_multimedia_par(yaml_params)
    return cpar


def get_sequence_par(yaml_params):
    """Get SequencePar from the sequence section: first, last, base_name."""
    seq = require("sequence", _section(yaml_params, "sequence"))
    return SequencePar(first=seq["first"], last=seq["last"], img_base_name=seq["base_name"])


def get_volume_par(yaml_params):
    """Get VolumePar from the criteria section.

    Key variations: criteria/volume, X_lay/x_lay, Zmin_lay/z_min_lay
    """
    vol = dict(_section(yaml_params, "criteria", "volume"))
    for name, alias in (("X_lay", "x_lay"), ("Zmin_lay", "z_min_lay"), ("Zmax_lay", "z_max_lay")):
        if name not in vol and alias in vol:
            vol[name] = vol[alias]
    require("criteria", vol)
    return VolumePar(**{k: vol[k] for k in ("X_lay", "Zmin_lay", "Zmax_lay", "cn", "cnx", "cny", "csumg",
                                             "eps0", "corrmin")})


def get_track_par_tuple(yaml_params):
    """Get TrackParTuple from the track section: the search box is required.

    Key variations: track/tracking, angle/dangle, flagNewParticles/add
    """
    track = dict(_section(yaml_params, "track", "tracking"))
    if "angle" not in track and "dangle" in track:
        track["angle"] = track["dangle"]
    require("track", track)
    add = track["add"] if "add" in track else _option(track, "track", "flagNewParticles")
    return TrackParTuple(
        dvxmin=track["dvxmin"],
        dvxmax=track["dvxmax"],
        dvymin=track["dvymin"],
        dvymax=track["dvymax"],
        dvzmin=track["dvzmin"],
        dvzmax=track["dvzmax"],
        dangle=track["angle"],
        dacc=track["dacc"],
        add=int(add),
        # not read by any tracker; present only in the tuple's layout
        dsumg=track.get("dsumg", 0.0),
        dn=track.get("dn", 0.0),
        dnx=track.get("dnx", 0.0),
        dny=track.get("dny", 0.0),
    )


def get_target_par(yaml_params):
    """Get TargetPar from targ_rec (particle images), or from detect_plate (calibration
    target) if there is no targ_rec section, as the pipeline does."""
    targ = _section(yaml_params, "targ_rec", "targ")
    if targ:
        require("targ_rec", targ)
        return TargetPar(
            gvthres=list(targ["gvthres"]),
            discont=targ["disco"],
            cr_sz=_option(targ, "targ_rec", "cr_sz"),
            **{k: targ[k] for k in ("nnmin", "nnmax", "nxmin", "nxmax", "nymin", "nymax", "sumg_min")},
        )
    plate = require("detect_plate", _section(yaml_params, "detect_plate", "plate"))
    return TargetPar(
        gvthres=[plate[f"gvth_{i}"] for i in range(1, 5)],
        discont=plate["tol_dis"],
        nnmin=plate["min_npix"],
        nnmax=plate["max_npix"],
        nxmin=plate["min_npix_x"],
        nxmax=plate["max_npix_x"],
        nymin=plate["min_npix_y"],
        nymax=plate["max_npix_y"],
        sumg_min=plate["sum_grey"],
        cr_sz=_option(plate, "detect_plate", "size_cross"),
    )


def get_calibration_par(yaml_params):
    """Get CalibrationPar from the cal_ori section: fixp_name, img_cal_name, img_ori."""
    cal = require("cal_ori", _section(yaml_params, "cal_ori", "calib"))
    return CalibrationPar(
        fixp_name=cal["fixp_name"],
        img_cal_name=cal["img_cal_name"],
        img_ori=cal["img_ori"],
        tiff_flag=1 if _option(cal, "cal_ori", "tiff_flag") else 0,
        pair_flag=1 if _option(cal, "cal_ori", "pair_flag") else 0,
        chfield=_option(cal, "cal_ori", "chfield"),
    )


#: OrientPar flag -> the YAML key of the orient section
_ORIENT_KEYS = {
    "ccflag": "cc", "xhflag": "xh", "yhflag": "yh", "k1flag": "k1", "k2flag": "k2", "k3flag": "k3",
    "p1flag": "p1", "p2flag": "p2", "scxflag": "scale", "sheflag": "shear", "interfflag": "interf",
}


def get_orient_par(yaml_params):
    """Get OrientPar from the orient section (the keys the GUI writes: cc, xh, ..., interf)."""
    orient = _section(yaml_params, "orient")
    return OrientPar(
        useflag=int(orient.get("useflag", 0)),
        **{flag: int(_option(orient, "orient", key)) for flag, key in _ORIENT_KEYS.items()},
    )


def get_multiplanes_par(yaml_params):
    """Get MultiPlanesPar from the multi_planes section."""
    mp = _section(yaml_params, "multi_planes")
    return MultiPlanesPar(num_planes=_option(mp, "multi_planes", "n_planes"),
                          filename=_option(mp, "multi_planes", "plane_name"))


def get_examine_par(yaml_params):
    """Get ExaminePar from the examine section."""
    exam = _section(yaml_params, "examine")
    return ExaminePar(examine_flag=_option(exam, "examine", "Examine_Flag"),
                      combine_flag=_option(exam, "examine", "Combine_Flag"))


def get_pft_version_par(yaml_params):
    """Get PftVersionPar from the pft_version section."""
    pft = _section(yaml_params, "pft_version")
    return PftVersionPar(existing_target_flag=_option(pft, "pft_version", "Existing_Target"))


def get_all_params(yaml_params):
    """Get all algorithm parameters at once.

    Returns a dict with all parameter objects.
    Useful for debugging or batch operations.
    """
    return {
        "cpar": get_control_par(yaml_params),
        "spar": get_sequence_par(yaml_params),
        "vpar": get_volume_par(yaml_params),
        "tpar": get_track_par_tuple(yaml_params),
        "targpar": get_target_par(yaml_params),
        "calpar": get_calibration_par(yaml_params),
        "orientpar": get_orient_par(yaml_params),
        "multiplanespar": get_multiplanes_par(yaml_params),
        "examinepar": get_examine_par(yaml_params),
        "pftversionpar": get_pft_version_par(yaml_params),
    }
