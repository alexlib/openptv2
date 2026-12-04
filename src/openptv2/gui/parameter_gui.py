from traits.api import Bool, Dict, Enum, Float, HasTraits, Int, List, Str
from traitsui.api import (
    EnumEditor,
    Group,
    Handler,
    HGroup,
    Item,
    Tabbed,
    VGroup,
    View,
    spring,
)

from openptv2.tracking_setup import (
    DIRECTION_LABELS,
    DIRECTIONS,
    TRACKER_LABELS,
    TRACKERS,
    TrackingSetup,
    apply_tracking_setup,
    resolve_tracking_setup,
)

from .experiment import Experiment

DEFAULT_STRING = "---"
DEFAULT_INT = -999
DEFAULT_FLOAT = -999.0

DEFAULT_SPLITTER_ORDER = [0, 1, 3, 2]


def parse_splitter_order(text) -> list:
    """Parse a '0,1,3,2'-style string into a permutation of [0, 1, 2, 3]."""
    try:
        order = [int(v) for v in str(text).replace(",", " ").split()]
    except ValueError:
        order = []
    if sorted(order) != [0, 1, 2, 3]:
        print(
            f"Warning: invalid splitter order {text!r}; "
            f"using default {DEFAULT_SPLITTER_ORDER}"
        )
        return list(DEFAULT_SPLITTER_ORDER)
    return order


# define handler function for main parameters
class ParamHandler(Handler):
    def closed(self, info, is_ok):
        if is_ok:
            main_params = info.object
            experiment = main_params.experiment

            print("Updating parameters via Experiment...")

            # Update top-level num_cams
            experiment.pm.parameters["num_cams"] = main_params.Num_Cam

            # Update ptv.par
            img_name = [
                main_params.Name_1_Image,
                main_params.Name_2_Image,
                main_params.Name_3_Image,
                main_params.Name_4_Image,
            ]
            img_cal_name = [
                main_params.Cali_1_Image,
                main_params.Cali_2_Image,
                main_params.Cali_3_Image,
                main_params.Cali_4_Image,
            ]

            img_name = img_name[: main_params.Num_Cam]
            img_cal_name = img_cal_name[: main_params.Num_Cam]

            # allcam wins over pairs: requiring all cameras leaves no room
            # for 2-camera pairs (except 2-cam rigs where pairs ARE all cams).
            pair_flag = bool(main_params.pair_Flag)
            if bool(main_params.Accept_OnlyAllCameras) and int(main_params.Num_Cam) > 2:
                pair_flag = False
            experiment.pm.parameters["ptv"].update(
                {
                    "img_name": img_name,
                    "img_cal": img_cal_name,
                    "hp_flag": main_params.HighPass,
                    "allcam_flag": main_params.Accept_OnlyAllCameras,
                    "pair_flag": pair_flag,
                    "triangulation": main_params.Triangulation,
                    "tiff_flag": main_params.tiff_flag,
                    "imx": main_params.imx,
                    "imy": main_params.imy,
                    "pix_x": main_params.pix_x,
                    "pix_y": main_params.pix_y,
                    "chfield": main_params.chfield,
                    "mmp_n1": main_params.Refr_Air,
                    "mmp_n2": main_params.Refr_Glass,
                    "mmp_n3": main_params.Refr_Water,
                    "mmp_d": main_params.Thick_Glass,
                    "splitter": main_params.Splitter,
                    "splitter_order": parse_splitter_order(main_params.Splitter_Order),
                    "negative": main_params.Negative,
                    "parallel_preprocess": main_params.Parallel_Preprocess,
                    "num_workers": main_params.Num_Workers,
                    "shared_pass": (
                        experiment.pm.parameters["ptv"].get("shared_pass")
                        if main_params.Shared_Pass
                        and isinstance(experiment.pm.parameters["ptv"].get("shared_pass"), (int, float))
                        and not isinstance(experiment.pm.parameters["ptv"].get("shared_pass"), bool)
                        and experiment.pm.parameters["ptv"].get("shared_pass") > 0
                        else bool(main_params.Shared_Pass)
                    ),
                    "light_check": (
                        experiment.pm.parameters["ptv"].get("light_check")
                        if main_params.Light_Check
                        and isinstance(experiment.pm.parameters["ptv"].get("light_check"), (int, float))
                        and not isinstance(experiment.pm.parameters["ptv"].get("light_check"), bool)
                        and experiment.pm.parameters["ptv"].get("light_check") > 0
                        else bool(main_params.Light_Check)
                    ),
                }
            )

            # Update cal_ori.par
            # experiment.pm.parameters['cal_ori'].update({
            #     'fixp_name': main_params.fixp_name,
            #     'img_cal_name': main_params.img_cal_name, 'img_ori': main_params.img_ori,
            #     'tiff_flag': main_params.tiff_flag, 'pair_flag': main_params.pair_Flag,
            #     'chfield': main_params.chfield
            # })

            # Update targ_rec.par
            gvthres = [
                main_params.Gray_Tresh_1,
                main_params.Gray_Tresh_2,
                main_params.Gray_Tresh_3,
                main_params.Gray_Tresh_4,
            ]
            gvthres = gvthres[: main_params.Num_Cam]

            experiment.pm.parameters["targ_rec"].update(
                {
                    "gvthres": gvthres,
                    "disco": main_params.Tol_Disc,
                    "nnmin": main_params.Min_Npix,
                    "nnmax": main_params.Max_Npix,
                    "nxmin": main_params.Min_Npix_x,
                    "nxmax": main_params.Max_Npix_x,
                    "nymin": main_params.Min_Npix_y,
                    "nymax": main_params.Max_Npix_y,
                    "sumg_min": main_params.Sum_Grey,
                    "cr_sz": main_params.Size_Cross,
                }
            )

            # Update pft_version.par
            if "pft_version" not in experiment.pm.parameters:
                experiment.pm.parameters["pft_version"] = {}
            experiment.pm.parameters["pft_version"]["Existing_Target"] = int(
                main_params.Existing_Target
            )

            # Update sequence.par
            base_name = [
                main_params.Basename_1_Seq,
                main_params.Basename_2_Seq,
                main_params.Basename_3_Seq,
                main_params.Basename_4_Seq,
            ]
            base_name = base_name[: main_params.Num_Cam]

            experiment.pm.parameters["sequence"].update(
                {
                    "base_name": base_name,
                    "first": main_params.Seq_First,
                    "last": main_params.Seq_Last,
                }
            )

            # Update criteria.par
            X_lay = [main_params.Xmin, main_params.Xmax]
            Zmin_lay = [main_params.Zmin1, main_params.Zmin2]
            Zmax_lay = [main_params.Zmax1, main_params.Zmax2]
            experiment.pm.parameters["criteria"].update(
                {
                    "X_lay": X_lay,
                    "Zmin_lay": Zmin_lay,
                    "Zmax_lay": Zmax_lay,
                    "cnx": main_params.Min_Corr_nx,
                    "cny": main_params.Min_Corr_ny,
                    "cn": main_params.Min_Corr_npix,
                    "csumg": main_params.Sum_gv,
                    "corrmin": main_params.Min_Weight_corr,
                    "eps0": main_params.Tol_Band,
                }
            )

            # Update masking parameters
            if "masking" not in experiment.pm.parameters:
                experiment.pm.parameters["masking"] = {}
            experiment.pm.parameters["masking"].update(
                {
                    "mask_flag": main_params.Subtr_Mask,
                    "mask_base_name": main_params.Base_Name_Mask,
                }
            )

            # Save all changes to the YAML file through the experiment
            experiment.save_active()
            print("Parameters saved successfully!")
            if main_params.Negative:
                print(
                    "[WARNING] You must reload images for 'Negative images?' to take effect."
                )


# define handler function for calibration parameters
class CalHandler(Handler):
    def closed(self, info, is_ok):
        if is_ok:
            calib_params = info.object
            experiment = calib_params.experiment
            num_cams = experiment.pm.parameters["num_cams"]

            print("Updating calibration parameters via Experiment...")

            # Update top-level num_cams
            # experiment.pm.parameters['num_cams'] = calib_params.n_img

            # Update ptv.par with some parameters that for some reason
            # are stored in Calibration Parameters GUI
            experiment.pm.parameters["ptv"].update(
                {
                    # 'tiff_flag': calib_params.tiff_head,
                    "imx": calib_params.h_image_size,
                    "imy": calib_params.v_image_size,
                    "pix_x": calib_params.h_pixel_size,
                    "pix_y": calib_params.v_pixel_size,
                    # 'chfield': calib_params.chfield,
                }
            )

            # Update cal_ori.par
            img_cal_name = [
                calib_params.cam_1,
                calib_params.cam_2,
                calib_params.cam_3,
                calib_params.cam_4,
            ]
            img_ori = [
                calib_params.ori_cam_1,
                calib_params.ori_cam_2,
                calib_params.ori_cam_3,
                calib_params.ori_cam_4,
            ]

            img_cal_name = img_cal_name[:num_cams]
            img_ori = img_ori[:num_cams]

            experiment.pm.parameters["cal_ori"].update(
                {
                    "fixp_name": calib_params.fixp_name,
                    "img_cal_name": img_cal_name,  # see above
                    "img_ori": img_ori,  # see above
                    #'tiff_flag': calib_params.tiff_head,
                    #'pair_flag': calib_params.pair_head,
                    #'chfield': calib_params.chfield,
                    "cal_splitter": calib_params._cal_splitter,
                }
            )

            # Update detect_plate.par
            if "detect_plate" not in experiment.pm.parameters:
                experiment.pm.parameters["detect_plate"] = {}
            experiment.pm.parameters["detect_plate"].update(
                {
                    "gvth_1": calib_params.grey_value_treshold_1,
                    "gvth_2": calib_params.grey_value_treshold_2,
                    "gvth_3": calib_params.grey_value_treshold_3,
                    "gvth_4": calib_params.grey_value_treshold_4,
                    "tol_dis": calib_params.tolerable_discontinuity,
                    "min_npix": calib_params.min_npix,
                    "max_npix": calib_params.max_npix,
                    "min_npix_x": calib_params.min_npix_x,
                    "max_npix_x": calib_params.max_npix_x,
                    "min_npix_y": calib_params.min_npix_y,
                    "max_npix_y": calib_params.max_npix_y,
                    "sum_grey": calib_params.sum_of_grey,
                    "size_cross": calib_params.size_of_crosses,
                }
            )

            experiment.pm.parameters.setdefault("sortgrid", {})[
                "radius"
            ] = calib_params.sortgrid_radius

            # Update ONLY the 'man_ori' section (legacy indices), never touch 'man_ori_coordinates' here
            nr1 = [
                calib_params.img_1_p1,
                calib_params.img_1_p2,
                calib_params.img_1_p3,
                calib_params.img_1_p4,
            ]
            nr2 = [
                calib_params.img_2_p1,
                calib_params.img_2_p2,
                calib_params.img_2_p3,
                calib_params.img_2_p4,
            ]
            nr3 = [
                calib_params.img_3_p1,
                calib_params.img_3_p2,
                calib_params.img_3_p3,
                calib_params.img_3_p4,
            ]
            nr4 = [
                calib_params.img_4_p1,
                calib_params.img_4_p2,
                calib_params.img_4_p3,
                calib_params.img_4_p4,
            ]
            nr = nr1 + nr2 + nr3 + nr4
            if "man_ori" not in experiment.pm.parameters:
                experiment.pm.parameters["man_ori"] = {}
            experiment.pm.parameters["man_ori"]["nr"] = nr
            # Do NOT update or remove 'man_ori_coordinates' here; that is managed only by calibration_gui

            # Update examine.par
            if "examine" not in experiment.pm.parameters:
                experiment.pm.parameters["examine"] = {}
            experiment.pm.parameters["examine"]["Examine_Flag"] = (
                calib_params.Examine_Flag
            )
            experiment.pm.parameters["examine"]["Combine_Flag"] = (
                calib_params.Combine_Flag
            )

            # Update orient.par
            if "orient" not in experiment.pm.parameters:
                experiment.pm.parameters["orient"] = {}
            experiment.pm.parameters["orient"].update(
                {
                    "pnfo": calib_params.point_number_of_orientation,
                    "cc": int(calib_params.cc),
                    "xh": int(calib_params.xh),
                    "yh": int(calib_params.yh),
                    "k1": int(calib_params.k1),
                    "k2": int(calib_params.k2),
                    "k3": int(calib_params.k3),
                    "p1": int(calib_params.p1),
                    "p2": int(calib_params.p2),
                    "scale": int(calib_params.scale),
                    "shear": int(calib_params.shear),
                    "interf": int(calib_params.interf),
                }
            )

            # Update shaking.par
            if "shaking" not in experiment.pm.parameters:
                experiment.pm.parameters["shaking"] = {}
            experiment.pm.parameters["shaking"].update(
                {
                    "shaking_first_frame": calib_params.shaking_first_frame,
                    "shaking_last_frame": calib_params.shaking_last_frame,
                    "shaking_max_num_points": calib_params.shaking_max_num_points,
                    "shaking_max_num_frames": calib_params.shaking_max_num_frames,
                    "shaking_tol_px": calib_params.shaking_tol_px,
                    "shaking_hold_cam": calib_params.shaking_hold_cam,
                }
            )

            # Update dumbbell.par
            if "dumbbell" not in experiment.pm.parameters:
                experiment.pm.parameters["dumbbell"] = {}
            experiment.pm.parameters["dumbbell"].update(
                {
                    "dumbbell_eps": calib_params.dumbbell_eps,
                    "dumbbell_scale": calib_params.dumbbell_scale,
                    "dumbbell_gradient_descent": calib_params.dumbbell_gradient_descent,
                    "dumbbell_penalty_weight": calib_params.dumbbell_penalty_weight,
                    "dumbbell_step": calib_params.dumbbell_step,
                    "dumbbell_niter": calib_params.dumbbell_niter,
                    "dumbbell_fixed_camera": calib_params.dumbbell_fixed_camera,
                }
            )

            # Save all changes to the YAML file through the experiment
            experiment.save_active()
            print("Calibration parameters saved successfully!")


class TrackHandler(Handler):
    def closed(self, info, is_ok):
        if is_ok:
            track_params = info.object
            experiment = track_params.experiment

            print("Updating tracking parameters via Experiment...")

            if "track" not in experiment.pm.parameters:
                experiment.pm.parameters["track"] = {}
            if "plugins" not in experiment.pm.parameters:
                experiment.pm.parameters["plugins"] = {}

            setup = TrackingSetup(
                tracker=track_params.tracker,
                direction=track_params.direction,
                postprocess=bool(track_params.postprocess),
                align_4cam=bool(track_params.align_4cam),
                holistic_rounds=int(track_params.holistic_rounds),
                shared_correction=bool(track_params.shared_correction),
                epi_weight=float(track_params.epi_weight),
                accel_gate=bool(track_params.accel_gate),
            )
            t_dict, p_dict = apply_tracking_setup(
                setup,
                {
                    "dvxmin": track_params.dvxmin,
                    "dvxmax": track_params.dvxmax,
                    "dvymin": track_params.dvymin,
                    "dvymax": track_params.dvymax,
                    "dvzmin": track_params.dvzmin,
                    "dvzmax": track_params.dvzmax,
                    "angle": track_params.angle,
                    "dacc": track_params.dacc,
                    "leaf_weight": track_params.leaf_weight,
                    "vfc_mode": track_params.vfc_mode,
                    "vfc_radius": track_params.vfc_radius,
                    "vfc_min_neighbors": int(track_params.vfc_min_neighbors),
                    "vfc_gate": (
                        None
                        if track_params.vfc_gate <= 0
                        else float(track_params.vfc_gate)
                    ),
                    "vfc_post_min_tol": track_params.vfc_post_min_tol,
                    "vfc_bootstrap": bool(track_params.vfc_bootstrap),
                    "vfc_affine": bool(track_params.vfc_affine),
                    **track_params.corrective_settings_to_write(),
                },
                experiment.pm.parameters.get("plugins", {}),
            )

            t_dict["leaf_weight"] = float(track_params.leaf_weight)
            experiment.pm.parameters["track"].update(t_dict)
            experiment.pm.parameters["plugins"].update(p_dict)

            # Keep the live GUI plugin selector in sync immediately, so the
            # next "Track" run picks up this choice without a detour
            # through the (now sequence-only) Plugins dialog -- see
            # ptv.run_tracking_plugin()'s persisted-selection preference,
            # which makes this belt-and-suspenders rather than load-bearing.
            live_plugins = getattr(experiment, "plugins", None)
            if live_plugins is not None and hasattr(live_plugins, "track_alg"):
                try:
                    live_plugins.track_alg = p_dict["selected_tracking"]
                except Exception:
                    pass

            experiment.save_active()
            print("Tracking parameters saved successfully!")


_CORRECTIVE_KEYS = (
    "corrective_passes",
    "corrective_release_ghosts",
    "corrective_forward",
)


def _custom_trackers(experiment) -> dict:
    """The experiment's own tracking plugins (its ``plugins/`` folder, beside the
    YAML) and those installed as packages: name -> first docstring line."""
    from pathlib import Path

    from openptv2.plugins.loader import custom_tracking_plugins

    pm = getattr(experiment, "pm", None)
    yaml_path = getattr(pm, "yaml_path", None) if pm is not None else None
    plugins_dir = Path(yaml_path).parent / "plugins" if yaml_path else None
    try:
        return custom_tracking_plugins(plugins_dir)
    except Exception as exc:  # the dialog must open whatever a plugin folder holds
        print(f"Warning: could not list the tracking plugins: {exc}")
        return {}


class Tracking_Params(HasTraits):
    tracker = Enum(*TRACKERS)  # per experiment: the kept trackers, then its plugins (see __init__)
    tracker_labels = Dict()  # tracker -> "NN:label" for the picker; NN keeps the order
    direction = Enum(*DIRECTIONS)
    epi_weight = Float(0.0)
    accel_gate = Bool(False)
    postprocess = Bool(True)
    align_4cam = Bool(False)
    dvxmin = Float()
    dvxmax = Float()
    dvymin = Float()
    dvymax = Float()
    dvzmin = Float()
    dvzmax = Float()
    angle = Float()
    dacc = Float()
    leaf_weight = Float()
    holistic_rounds = Int(0)
    shared_correction = Bool(False)
    vfc_mode = Enum("off", "pre", "post", "both")
    vfc_radius = Float(10.0)
    vfc_min_neighbors = Int(3)
    vfc_gate = Float(0.0)
    vfc_post_min_tol = Float(0.5)
    vfc_bootstrap = Bool(False)
    vfc_affine = Bool(False)
    corrective_passes = Int(2)  # the default 3D tracker runs 2 passes when the key is absent
    corrective_release_ghosts = Bool(True)
    corrective_forward = Bool(True)

    def _corrective_values(self) -> dict:
        return {
            "corrective_passes": int(self.corrective_passes),
            "corrective_release_ghosts": bool(self.corrective_release_ghosts),
            "corrective_forward": bool(self.corrective_forward),
        }

    def corrective_settings_to_write(self) -> dict:
        """The corrective-pass keys to save: only if the YAML had them or the user
        changed them (a YAML without them keeps the tracker's own default)."""
        in_yaml, loaded = self._corrective_loaded
        now = self._corrective_values()
        return now if in_yaml or now != loaded else {}

    def __init__(self, experiment: Experiment):
        super(Tracking_Params, self).__init__()
        self.experiment = experiment
        tracking_params = experiment.pm.get_section("track")
        plugins_params = experiment.pm.parameters.get("plugins", {})

        self.dvxmin = float(tracking_params.get("dvxmin", -10.0))
        self.dvxmax = float(tracking_params.get("dvxmax", 10.0))
        self.dvymin = float(tracking_params.get("dvymin", -10.0))
        self.dvymax = float(tracking_params.get("dvymax", 10.0))
        self.dvzmin = float(tracking_params.get("dvzmin", -10.0))
        self.dvzmax = float(tracking_params.get("dvzmax", 10.0))
        self.angle = float(tracking_params.get("angle", 120.0))
        self.dacc = float(tracking_params.get("dacc", 5.0))
        self.postprocess = bool(tracking_params.get("postprocess", True))
        self.leaf_weight = float(tracking_params.get("leaf_weight", 1.0))
        raw_vfc_mode = str(tracking_params.get("vfc_mode", "off"))
        self.vfc_mode = (
            raw_vfc_mode
            if raw_vfc_mode in ("off", "pre", "post", "both")
            else "off"
        )
        self.vfc_radius = float(tracking_params.get("vfc_radius", 10.0))
        self.vfc_min_neighbors = int(tracking_params.get("vfc_min_neighbors", 3))
        raw_gate = tracking_params.get("vfc_gate", None)
        self.vfc_gate = 0.0 if raw_gate is None else float(raw_gate)
        self.vfc_post_min_tol = float(tracking_params.get("vfc_post_min_tol", 0.5))
        self.vfc_bootstrap = bool(tracking_params.get("vfc_bootstrap", False))
        self.vfc_affine = bool(tracking_params.get("vfc_affine", False))
        self.corrective_passes = int(tracking_params.get("corrective_passes", 2))
        self.corrective_release_ghosts = bool(
            tracking_params.get("corrective_release_ghosts", True)
        )
        self.corrective_forward = bool(tracking_params.get("corrective_forward", True))
        # remembered so that saving the dialog does not add keys the YAML never had
        self._corrective_loaded = (
            any(k in tracking_params for k in _CORRECTIVE_KEYS),
            self._corrective_values(),
        )

        # the kept trackers, then the experiment's own tracking plugins (found by
        # their Tracking class, labelled with their docstring's first line)
        custom = _custom_trackers(experiment)
        options = [*TRACKERS, *(name for name in custom if name not in TRACKERS)]
        self.add_trait("tracker", Enum(*options))
        labels = [TRACKER_LABELS[t] for t in TRACKERS] + [
            f"{name} (plugin)" + (f" - {custom[name]}" if custom[name] else "")
            for name in options[len(TRACKERS):]
        ]
        # TraitsUI sorts the labels and strips an "NN:" prefix: the built-ins stay first
        self.tracker_labels = {
            option: f"{i:02d}:{label}" for i, (option, label) in enumerate(zip(options, labels))
        }
        # one resolver for new and old YAMLs (docs/trackers.md)
        setup = resolve_tracking_setup(tracking_params, plugins_params)
        if setup.tracker in options:
            self.tracker = setup.tracker
        else:
            if setup.custom:
                print(
                    f"Warning: tracking plugin {setup.tracker!r} is selected but not found in the "
                    f"experiment's plugins folder; showing {TRACKERS[0]!r}, which OK will save"
                )
            self.tracker = TRACKERS[0]
        self.direction = setup.direction
        self.postprocess = setup.postprocess
        self.align_4cam = setup.align_4cam
        self.holistic_rounds = setup.holistic_rounds
        self.shared_correction = setup.shared_correction
        self.epi_weight = setup.epi_weight
        self.accel_gate = setup.accel_gate

    Tracking_Params_View = View(
        VGroup(
            Item(
                name="tracker",
                label="Tracker:",
                editor=EnumEditor(name="object.tracker_labels"),
            ),
            Item(
                name="direction",
                label="Direction:",
                editor=EnumEditor(values=dict(DIRECTION_LABELS)),
            ),
            Item(
                name="postprocess",
                label="Post-process (trackcorr, fast_3d: reciprocity + gap bridging):",
                enabled_when="tracker != 'two_phase'",
            ),
            Item(
                name="align_4cam",
                label="Align 4-camera subsets (fixes 3-cam calibration jumps for all trackers):",
            ),
            show_border=True,
            label="Pipeline",
        ),
        VGroup(
            HGroup(
                Item(name="dvxmin", label="dvxmin (mm/frame):"),
                Item(name="dvxmax", label="dvxmax (mm/frame):"),
            ),
            HGroup(
                Item(name="dvymin", label="dvymin (mm/frame):"),
                Item(name="dvymax", label="dvymax (mm/frame):"),
            ),
            HGroup(
                Item(name="dvzmin", label="dvzmin (mm/frame):"),
                Item(name="dvzmax", label="dvzmax (mm/frame):"),
            ),
            HGroup(
                Item(name="angle", label="Angle [gon]:"),
                Item(name="dacc", label="dacc (mm/frame2):"),
            ),
            HGroup(
                Item(name="leaf_weight", label="two_phase: 2D leaf weight (0=off):",
                     enabled_when="tracker == 'two_phase'"),
                Item(name="shared_correction", label="Correct shared blobs (two_phase):",
                     enabled_when="tracker == 'two_phase'"),
                Item(name="holistic_rounds", label="Merged-blob rounds (two_phase; 0=off):",
                     enabled_when="tracker == 'two_phase'"),
            ),
            HGroup(
                Item(name="epi_weight", label="fast_3d: epipolar penalty (0=off):",
                     enabled_when="tracker == 'fast_3d'"),
                Item(name="accel_gate", label="fast_3d: limit by dacc/angle:",
                     enabled_when="tracker == 'fast_3d'"),
            ),
            show_border=True,
            label="Search Box & Kinematic Limits",
        ),
        VGroup(
            HGroup(
                Item(name="vfc_mode", label="VFC mode (off/pre/post/both):"),
                Item(name="vfc_radius", label="Radius (mm):"),
                Item(name="vfc_min_neighbors", label="Min neighbors:"),
            ),
            HGroup(
                Item(name="vfc_gate", label="Pre-gate (mm/f, 0=off):"),
                Item(name="vfc_post_min_tol", label="Post min tol (mm/f):"),
            ),
            HGroup(
                Item(name="vfc_bootstrap", label="Cold-start bootstrap:"),
                Item(name="vfc_affine", label="Affine consensus (tr(A)=0):"),
            ),
            show_border=True,
            label="Spatial Consensus (VFC — Two-Phase Tracker)",
        ),
        VGroup(
            HGroup(
                Item(name="corrective_passes", label="Passes (0=off, 1 is enough):"),
                Item(name="corrective_release_ghosts", label="Release ghosts:"),
                Item(name="corrective_forward", label="Extend track ends too:"),
            ),
            show_border=True,
            label="Corrective Pass (extend tracks with free detections; "
            "default 3D tracker)",
        ),
        buttons=["Undo", "OK", "Cancel"],
        handler=TrackHandler(),
        title="Tracking Parameters",
    )


class Main_Params(HasTraits):
    # Panel 1: General
    Num_Cam = Int(label="Number of cameras: ")
    Accept_OnlyAllCameras = Bool(label="Accept only points seen from all cameras?")
    pair_Flag = Bool(label="Include pairs")
    Triangulation = Enum(
        "lsq", "pairs", "weighted", label="3D from rays (lsq = nearest all rays)"
    )
    pair_enable_flag = True
    all_enable_flag = False
    # hp_enable_flag = Bool()
    negative_image_flag = Bool()
    Splitter = Bool(label="Split images into 4?")
    Splitter_Order = Str("0,1,3,2", label="Splitter view order (TL,TR,BL,BR)")

    tiff_flag = Bool()
    imx = Int()
    imy = Int()
    pix_x = Float()
    pix_y = Float()
    chfield = Int()
    img_cal_name = List()

    fixp_name = Str()
    img_ori = List()

    Name_1_Image = Str(label="Name of 1. image")
    Name_2_Image = Str(label="Name of 2. image")
    Name_3_Image = Str(label="Name of 3. image")
    Name_4_Image = Str(label="Name of 4. image")
    Cali_1_Image = Str(label="Calibration data for 1. image")
    Cali_2_Image = Str(label="Calibration data for 2. image")
    Cali_3_Image = Str(label="Calibration data for 3. image")
    Cali_4_Image = Str(label="Calibration data for 4. image")

    Refr_Air = Float(label="Air (n):")
    Refr_Glass = Float(label="Glass (n):")
    Refr_Water = Float(label="Water (n):")
    Thick_Glass = Float(label="Glass thickness (mm):")

    # New panel 2: ImageProcessing
    HighPass = Bool(label="High pass filter")
    Gray_Tresh_1 = Int(label="1st image (0-255)")
    Gray_Tresh_2 = Int(label="2nd image (0-255)")
    Gray_Tresh_3 = Int(label="3rd image (0-255)")
    Gray_Tresh_4 = Int(label="4th image (0-255)")
    Min_Npix = Int(label="min npix (px)")
    Max_Npix = Int(label="max npix (px)")
    Min_Npix_x = Int(label="min npix x (px)")
    Max_Npix_x = Int(label="max npix x (px)")
    Min_Npix_y = Int(label="min npix y (px)")
    Max_Npix_y = Int(label="max npix y (px)")
    Sum_Grey = Int(label="Sum of grey (0-255 sum)")
    Tol_Disc = Int(label="Tolerable discont. (grey)")
    Size_Cross = Int(label="Size of crosses (px)")
    Subtr_Mask = Bool(label="Subtract mask")
    Base_Name_Mask = Str(label="Base name for the mask")
    Existing_Target = Bool(label="Use existing_target files?")
    Negative = Bool(label="Negative images?")

    # New panel 3: Sequence
    Seq_First = Int(label="First sequence image:")
    Seq_Last = Int(label="Last sequence image:")
    Basename_1_Seq = Str(label="Basename for 1. sequence")
    Basename_2_Seq = Str(label="Basename for 2. sequence")
    Basename_3_Seq = Str(label="Basename for 3. sequence")
    Basename_4_Seq = Str(label="Basename for 4. sequence")
    Parallel_Preprocess = Bool(label="Parallel Pre-processing")
    Num_Workers = Int(label="Number of workers (0 for auto)")

    # Panel 4: ObservationVolume
    Xmin = Float(label="Xmin (mm)")
    Xmax = Float(label="Xmax (mm)")
    Zmin1 = Float(label="Zmin (mm)")
    Zmin2 = Float(label="Zmin (mm)")
    Zmax1 = Float(label="Zmax (mm)")
    Zmax2 = Float(label="Zmax (mm)")

    # Panel 5: ParticleDetection
    Min_Corr_nx = Float(label="min corr for ratio nx")
    Min_Corr_ny = Float(label="min corr for ratio ny")
    Min_Corr_npix = Float(label="min corr for ratio npix")
    Sum_gv = Float(label="sum of gv")
    Min_Weight_corr = Float(label="min for weighted correlation")
    Tol_Band = Float(label="eps0, epipolar band (mm)")
    Shared_Pass = Bool(label="Shared-blob second pass (recover overlapping particles)")
    Light_Check = Bool(label="Light check on 3-cam points (drop ghosts)")

    Group1 = Group(
        Group(
            Item(name="Num_Cam", width=30),
            Item(name="Splitter"),
            Item(name="Splitter_Order", enabled_when="Splitter"),
            Item(name="Accept_OnlyAllCameras", enabled_when="all_enable_flag"),
            Item(name="pair_Flag", enabled_when="pair_enable_flag"),
            Item(name="Triangulation"),
            orientation="horizontal",
        ),
        Group(
            Group(
                Item(name="Name_1_Image", width=150),
                Item(name="Name_2_Image"),
                Item(name="Name_3_Image"),
                Item(name="Name_4_Image"),
                orientation="vertical",
            ),
            Group(
                Item(name="Cali_1_Image", width=150),
                Item(name="Cali_2_Image"),
                Item(name="Cali_3_Image"),
                Item(name="Cali_4_Image"),
                orientation="vertical",
            ),
            orientation="horizontal",
        ),
        orientation="vertical",
        label="General",
    )

    Group2 = Group(
        Group(
            Item(name="Refr_Air"),
            Item(name="Refr_Glass"),
            Item(name="Refr_Water"),
            Item(name="Thick_Glass"),
            orientation="horizontal",
        ),
        label="Refractive Indices",
        show_border=True,
        orientation="vertical",
    )

    Group3 = Group(
        Group(
            Item(name="Gray_Tresh_1"),
            Item(name="Gray_Tresh_2"),
            Item(name="Gray_Tresh_3"),
            Item(name="Gray_Tresh_4"),
            label="Gray value treshold: ",
            show_border=True,
            orientation="horizontal",
        ),
        Group(
            Group(
                Item(name="Min_Npix"),
                Item(name="Max_Npix"),
                Item(name="Sum_Grey"),
                orientation="vertical",
            ),
            Group(
                Item(name="Min_Npix_x"),
                Item(name="Max_Npix_x"),
                Item(name="Tol_Disc"),
                orientation="vertical",
            ),
            Group(
                Item(name="Min_Npix_y"),
                Item(name="Max_Npix_y"),
                Item(name="Size_Cross"),
                orientation="vertical",
            ),
            orientation="horizontal",
        ),
        Group(
            Item(name="Subtr_Mask"),
            Item(name="Base_Name_Mask"),
            Item(name="Existing_Target"),
            Item(name="HighPass"),
            Item(name="Negative"),
            orientation="horizontal",
        ),
        orientation="vertical",
        show_border=True,
        label="Particle recognition",
    )

    Group4 = Group(
        Group(
            Item(name="Seq_First"),
            Item(name="Seq_Last"),
            orientation="horizontal",
        ),
        Group(
            Item(name="Basename_1_Seq"),
            Item(name="Basename_2_Seq"),
            Item(name="Basename_3_Seq"),
            Item(name="Basename_4_Seq"),
            orientation="vertical",
        ),
        Group(
            Item(name="Parallel_Preprocess"),
            Item(name="Num_Workers"),
            orientation="horizontal",
        ),
        label="Parameters for sequence processing",
        orientation="vertical",
        show_border=True,
    )

    Group5 = Group(
        Group(Item(name="Xmin"), Item(name="Xmax"), orientation="vertical"),
        Group(Item(name="Zmin1"), Item(name="Zmin2"), orientation="vertical"),
        Group(Item(name="Zmax1"), Item(name="Zmax2"), orientation="vertical"),
        orientation="horizontal",
        label="Observation Volume",
        show_border=True,
    )

    Group6 = Group(
        Group(
            Group(
                Item(name="Min_Corr_nx"),
                Item(name="Min_Corr_npix"),
                Item(name="Min_Weight_corr"),
                orientation="vertical",
            ),
            Group(
                Item(name="Min_Corr_ny"),
                Item(name="Sum_gv"),
                Item(name="Tol_Band"),
                orientation="vertical",
            ),
            orientation="horizontal",
        ),
        Group(
            Item(name="Shared_Pass"),
            Item(name="Light_Check"),
            orientation="horizontal",
        ),
        orientation="vertical",
        label="Criteria for correspondences",
        show_border=True,
    )

    Main_Params_View = View(
        Tabbed(Group1, Group2, Group3, Group4, Group5, Group6),
        resizable=True,
        width=0.5,
        height=0.3,
        dock="horizontal",
        buttons=["Undo", "OK", "Cancel"],
        handler=ParamHandler(),
        title="Main Parameters",
    )

    def _pair_Flag_fired(self):
        if self.pair_Flag:
            self.all_enable_flag = False
            # pairs and allcam are mutually exclusive: enabling pairs
            # releases the allcam requirement.
            self.Accept_OnlyAllCameras = False
        else:
            self.all_enable_flag = True

    def _Accept_OnlyAllCameras_fired(self):
        if self.Accept_OnlyAllCameras:
            self.pair_enable_flag = False
            # allcam wins over pairs: auto-uncheck pairs.
            self.pair_Flag = False
        else:
            self.pair_enable_flag = True

    def _reload(self, num_cams: int, pm):
        global_n_cam = num_cams
        ptv_params = pm.get_section("ptv")

        img_names = ptv_params["img_name"]
        for i, name in enumerate(img_names):
            if name is not None and i < global_n_cam:
                setattr(self, f"Name_{i + 1}_Image", name)

        img_cals = ptv_params["img_cal"]
        for i, cal in enumerate(img_cals):
            if cal is not None and i < global_n_cam:
                setattr(self, f"Cali_{i + 1}_Image", cal)

        self.Refr_Air = ptv_params["mmp_n1"]
        self.Refr_Glass = ptv_params["mmp_n2"]
        self.Refr_Water = ptv_params["mmp_n3"]
        self.Thick_Glass = ptv_params["mmp_d"]
        self.Accept_OnlyAllCameras = bool(ptv_params["allcam_flag"])
        tri = str(ptv_params.get("triangulation", "lsq"))
        self.Triangulation = tri if tri in ("lsq", "pairs", "weighted") else "lsq"
        if "pair_flag" in ptv_params:
            self.pair_Flag = bool(ptv_params["pair_flag"])
        elif "use_pairs" in ptv_params:
            self.pair_Flag = bool(ptv_params["use_pairs"])
        else:
            try:
                cal_ori = pm.get_section("cal_ori")
                self.pair_Flag = bool(cal_ori.get("pair_flag", False))
            except Exception:
                self.pair_Flag = False
        # allcam wins over pairs on load as well.
        if self.Accept_OnlyAllCameras and int(global_n_cam) > 2:
            self.pair_Flag = False
            self.pair_enable_flag = False
        else:
            self.pair_enable_flag = True
        self.Num_Cam = global_n_cam
        self.HighPass = bool(ptv_params["hp_flag"])
        self.tiff_flag = bool(ptv_params["tiff_flag"])
        self.imx = int(ptv_params["imx"])
        self.imy = int(ptv_params["imy"])
        self.pix_x = ptv_params["pix_x"]
        self.pix_y = ptv_params["pix_y"]
        self.chfield = int(ptv_params["chfield"])
        self.Negative = bool(ptv_params.get("negative", False))
        self.Splitter = bool(ptv_params.get("splitter", False))
        self.Splitter_Order = ",".join(
            str(v) for v in ptv_params.get("splitter_order", DEFAULT_SPLITTER_ORDER)
        )

        targ_rec_params = pm.get_section("targ_rec")
        gvthres = targ_rec_params["gvthres"]
        for i in range(num_cams):
            if i < len(gvthres):
                setattr(self, f"Gray_Tresh_{i + 1}", int(gvthres[i]))

        self.Min_Npix = int(targ_rec_params["nnmin"])
        self.Max_Npix = int(targ_rec_params["nnmax"])
        self.Min_Npix_x = int(targ_rec_params["nxmin"])
        self.Max_Npix_x = int(targ_rec_params["nxmax"])
        self.Min_Npix_y = int(targ_rec_params["nymin"])
        self.Max_Npix_y = int(targ_rec_params["nymax"])
        self.Sum_Grey = int(targ_rec_params["sumg_min"])
        self.Tol_Disc = int(targ_rec_params["disco"])
        self.Size_Cross = int(targ_rec_params["cr_sz"])

        pft_version_params = pm.get_section("pft_version")
        self.Existing_Target = bool(pft_version_params["Existing_Target"])

        sequence_params = pm.get_section("sequence")
        base_names = sequence_params["base_name"]
        for i, base_name in enumerate(base_names):
            if base_name is not None and i < global_n_cam:
                setattr(self, f"Basename_{i + 1}_Seq", base_name)

        self.Seq_First = int(sequence_params["first"])
        self.Seq_Last = int(sequence_params["last"])

        self.Parallel_Preprocess = bool(ptv_params.get("parallel_preprocess", False))
        self.Num_Workers = int(ptv_params.get("num_workers", 0))
        sp_val = ptv_params.get("shared_pass", False)
        self.Shared_Pass = bool(sp_val) and (not isinstance(sp_val, (int, float)) or sp_val > 0)
        lc_val = ptv_params.get("light_check", False)
        self.Light_Check = bool(lc_val) and (not isinstance(lc_val, (int, float)) or lc_val > 0)

        criteria_params = pm.get_section("criteria")
        X_lay = criteria_params["X_lay"]
        self.Xmin, self.Xmax = X_lay[:2]
        Zmin_lay = criteria_params["Zmin_lay"]
        self.Zmin1, self.Zmin2 = Zmin_lay[:2]
        Zmax_lay = criteria_params["Zmax_lay"]
        self.Zmax1, self.Zmax2 = Zmax_lay[:2]
        self.Min_Corr_nx = criteria_params["cnx"]
        self.Min_Corr_ny = criteria_params["cny"]
        self.Min_Corr_npix = criteria_params["cn"]
        self.Sum_gv = criteria_params["csumg"]
        self.Min_Weight_corr = criteria_params["corrmin"]
        self.Tol_Band = criteria_params["eps0"]

        masking_params = pm.get_section("masking")
        self.Subtr_Mask = masking_params["mask_flag"]
        self.Base_Name_Mask = masking_params["mask_base_name"]

    def __init__(self, experiment: Experiment):
        HasTraits.__init__(self)
        self.experiment = experiment
        self._reload(experiment.get_n_cam(), experiment.pm)


# -----------------------------------------------------------------------------
class Calib_Params(HasTraits):
    # general and unsed variables
    # pair_enable_flag = Bool(True)
    num_cams = Int
    img_name = List
    img_cal = List
    hp_flag = Bool(label="highpass")
    # allcam_flag = Bool(False, label="all camera targets")
    mmp_n1 = Float
    mmp_n2 = Float
    mmp_n3 = Float
    mmp_d = Float
    _cal_splitter = Bool(label="Split calibration image into 4?")

    # images data
    cam_1 = Str(label="Calibration picture camera 1")
    cam_2 = Str(label="Calibration picture camera 2")
    cam_3 = Str(label="Calibration picture camera 3")
    cam_4 = Str(label="Calibration picture camera 4")
    ori_cam_1 = Str(label="Orientation data picture camera 1")
    ori_cam_2 = Str(label="Orientation data picture camera 2")
    ori_cam_3 = Str(label="Orientation data picture camera 3")
    ori_cam_4 = Str(label="Orientation data picture camera 4")

    fixp_name = Str(label="File of Coordinates on plate")
    # tiff_head = Bool(True, label="TIFF-Header")
    # pair_head = Bool(True, label="Include pairs")
    # chfield = Enum("Frame", "Field odd", "Field even")

    Group1_1 = Group(
        Item(name="cam_1"),
        Item(name="cam_2"),
        Item(name="cam_3"),
        Item(name="cam_4"),
        label="Calibration images",
        show_border=True,
    )
    Group1_2 = Group(
        Item(name="ori_cam_1"),
        Item(name="ori_cam_2"),
        Item(name="ori_cam_3"),
        Item(name="ori_cam_4"),
        label="Orientation data",
        show_border=True,
    )
    Group1_3 = Group(
        Item(name="fixp_name"),
        # Group(
        #     # Item(name="tiff_head"),
        #     # Item(name="pair_head", enabled_when="pair_enable_flag"),
        #     # Item(name="chfield", show_label=False, style="custom"),
        #     orientation="vertical",
        #     columns=3,
        # ),
        orientation="vertical",
    )

    Group1 = Group(
        Group1_1,
        Group1_2,
        Group1_3,
        orientation="vertical",
        label="Images Data",
    )

    # calibration data detection

    h_image_size = Int(label="Image size horizontal")
    v_image_size = Int(label="Image size vertical")
    h_pixel_size = Float(label="Pixel size horizontal")
    v_pixel_size = Float(label="Pixel size vertical")

    grey_value_treshold_1 = Int(label="First Image")
    grey_value_treshold_2 = Int(label="Second Image (0-255)")
    grey_value_treshold_3 = Int(label="Third Image (0-255)")
    grey_value_treshold_4 = Int(label="Forth Image (0-255)")
    tolerable_discontinuity = Int(label="Tolerable discont. (grey)")
    min_npix = Int(label="min npix (px)")
    min_npix_x = Int(label="min npix in x (px)")
    min_npix_y = Int(label="min npix in y (px)")
    max_npix = Int(label="max npix (px)")
    max_npix_x = Int(label="max npix in x (px)")
    max_npix_y = Int(label="max npix in y (px)")
    sum_of_grey = Int(label="Sum of grey (0-255 sum)")
    size_of_crosses = Int(label="Size of crosses (px)")
    sortgrid_radius = Int(5, label="Sortgrid search radius (px)")

    Group2_1 = Group(
        Item(name="h_image_size"),
        Item(name="v_image_size"),
        Item(name="h_pixel_size"),
        Item(name="v_pixel_size"),
        label="Image properties",
        show_border=True,
        orientation="horizontal",
    )

    Group2_2 = (
        Group(
            Item(name="grey_value_treshold_1"),
            Item(name="grey_value_treshold_2"),
            Item(name="grey_value_treshold_3"),
            Item(name="grey_value_treshold_4"),
            orientation="horizontal",
            label="Grayvalue threshold",
            show_border=True,
        ),
    )

    Group2_3 = Group(
        Group(
            Item(name="min_npix"),
            Item(name="min_npix_x"),
            Item(name="min_npix_y"),
            orientation="vertical",
        ),
        Group(
            Item(name="max_npix"),
            Item(name="max_npix_x"),
            Item(name="max_npix_y"),
            orientation="vertical",
        ),
        Group(
            Item(name="tolerable_discontinuity"),
            Item(name="sum_of_grey"),
            Item(name="size_of_crosses"),
            Item(name="sortgrid_radius"),
            orientation="vertical",
        ),
        orientation="horizontal",
    )

    Group2 = Group(
        Group2_1,
        Group2_2,
        Group2_3,
        orientation="vertical",
        label="Calibration Data Detection",
    )

    # manuel pre orientation
    img_1_p1 = Int(label="P1")
    img_1_p2 = Int(label="P2")
    img_1_p3 = Int(label="P3")
    img_1_p4 = Int(label="P4")
    img_2_p1 = Int(label="P1")
    img_2_p2 = Int(label="P2")
    img_2_p3 = Int(label="P3")
    img_2_p4 = Int(label="P4")
    img_3_p1 = Int(label="P1")
    img_3_p2 = Int(label="P2")
    img_3_p3 = Int(label="P3")
    img_3_p4 = Int(label="P4")
    img_4_p1 = Int(label="P1")
    img_4_p2 = Int(label="P2")
    img_4_p3 = Int(label="P3")
    img_4_p4 = Int(label="P4")

    Group3_1 = Group(
        Item(name="img_1_p1"),
        Item(name="img_1_p2"),
        Item(name="img_1_p3"),
        Item(name="img_1_p4"),
        orientation="horizontal",
        label="Image 1",
        show_border=True,
    )
    Group3_2 = Group(
        Item(name="img_2_p1"),
        Item(name="img_2_p2"),
        Item(name="img_2_p3"),
        Item(name="img_2_p4"),
        orientation="horizontal",
        label="Image 2",
        show_border=True,
    )
    Group3_3 = Group(
        Item(name="img_3_p1"),
        Item(name="img_3_p2"),
        Item(name="img_3_p3"),
        Item(name="img_3_p4"),
        orientation="horizontal",
        label="Image 3",
        show_border=True,
    )
    Group3_4 = Group(
        Item(name="img_4_p1"),
        Item(name="img_4_p2"),
        Item(name="img_4_p3"),
        Item(name="img_4_p4"),
        orientation="horizontal",
        label="Image 4",
        show_border=True,
    )
    Group3 = Group(
        Group3_1,
        Group3_2,
        Group3_3,
        Group3_4,
        show_border=True,
        label="Manual pre-orientation",
    )

    # calibration orientation param.

    Examine_Flag = Bool(False, label="Calibrate with different Z")
    Combine_Flag = Bool(False, label="Combine preprocessed planes")

    point_number_of_orientation = Int(label="Point number of orientation")
    cc = Bool(False, label="cc")
    xh = Bool(False, label="xh")
    yh = Bool(False, label="yh")
    k1 = Bool(False, label="k1")
    k2 = Bool(False, label="k2")
    k3 = Bool(False, label="k3")
    p1 = Bool(False, label="p1")
    p2 = Bool(False, label="p2")
    scale = Bool(False, label="scale")
    shear = Bool(False, label="shear")
    interf = Bool(False, label="interf (fit glass-interface tilt)")

    Group4_0 = Group(
        Item(name="Examine_Flag"), Item(name="Combine_Flag"), show_border=True
    )

    Group4_1 = Group(
        Item(name="cc"),
        Item(name="xh"),
        Item(name="yh"),
        orientation="vertical",
        columns=3,
    )
    Group4_2 = Group(
        Item(name="k1"),
        Item(name="k2"),
        Item(name="k3"),
        Item(name="p1"),
        Item(name="p2"),
        orientation="vertical",
        columns=5,
        label="Lens distortion(Brown)",
        show_border=True,
    )
    Group4_3 = Group(
        Item(name="scale"),
        Item(name="shear"),
        orientation="vertical",
        columns=2,
        label="Affin transformation",
        show_border=True,
    )
    Group4_4 = Group(
        Item(name="interf"),
        label="Glass-interface tilt",
        show_border=True,
    )

    Group4 = Group(
        Group(
            Group4_0,
            Item(name="point_number_of_orientation"),
            Group4_1,
            Group4_2,
            Group4_3,
            Group4_4,
            label=" Orientation Parameters ",
            show_border=True,
        ),
        orientation="horizontal",
        show_border=True,
        label="Calibration Orientation Param.",
    )

    dumbbell_eps = Float(label="dumbbell epsilon (mm)")
    dumbbell_scale = Float(label="dumbbell scale (mm)")
    dumbbell_gradient_descent = Float(label="dumbbell gradient descent factor")
    dumbbell_penalty_weight = Float(label="weight for dumbbell penalty")
    dumbbell_step = Int(label="step size through sequence")
    dumbbell_niter = Int(label="number of iterations per click")
    dumbbell_fixed_camera = Int(label="fixed camera (0=auto)")

    Group5 = HGroup(
        VGroup(
            Item(name="dumbbell_eps"),
            Item(name="dumbbell_scale"),
            Item(name="dumbbell_gradient_descent"),
            Item(name="dumbbell_penalty_weight"),
            Item(name="dumbbell_step"),
            Item(name="dumbbell_niter"),
            Item(name="dumbbell_fixed_camera"),
        ),
        spring,
        label="Dumbbell calibration parameters",
        show_border=True,
    )

    shaking_first_frame = Int(label="shaking first frame")
    shaking_last_frame = Int(label="shaking last frame")
    shaking_max_num_points = Int(label="shaking max num points")
    shaking_max_num_frames = Int(label="shaking max num frames")
    shaking_tol_px = Float(2.0, label="match tolerance (px)")
    shaking_hold_cam = Int(0, label="held camera (0=auto, 1..N=cam)")

    Group6 = HGroup(
        VGroup(
            Item(
                name="shaking_first_frame",
            ),
            Item(name="shaking_last_frame"),
            Item(name="shaking_max_num_points"),
            Item(name="shaking_max_num_frames"),
            Item(name="shaking_tol_px"),
            Item(name="shaking_hold_cam"),
        ),
        spring,
        label="Shaking calibration parameters",
        show_border=True,
    )

    Calib_Params_View = View(
        Tabbed(Group1, Group2, Group3, Group4, Group5, Group6),
        buttons=["Undo", "OK", "Cancel"],
        handler=CalHandler(),
        title="Calibration Parameters",
    )

    def _reload(self, num_cams, pm):
        global_n_cam = num_cams

        ptv_params = pm.get_section("ptv")
        self.h_image_size = int(ptv_params["imx"])
        self.v_image_size = int(ptv_params["imy"])
        self.h_pixel_size = ptv_params["pix_x"]
        self.v_pixel_size = ptv_params["pix_y"]
        self.hp_flag = bool(ptv_params["hp_flag"])

        cal_ori_params = pm.get_section("cal_ori")
        cal_names = list(cal_ori_params.get("img_cal_name", []))
        cal_names += [""] * max(0, global_n_cam - len(cal_names))
        for i in range(global_n_cam):
            setattr(self, f"cam_{i + 1}", cal_names[i])

        ori_names = list(cal_ori_params.get("img_ori", []))
        ori_names += [""] * max(0, global_n_cam - len(ori_names))
        for i in range(global_n_cam):
            setattr(self, f"ori_cam_{i + 1}", ori_names[i])

        self.fixp_name = cal_ori_params["fixp_name"]
        self._cal_splitter = bool(cal_ori_params["cal_splitter"])

        detect_plate_params = pm.get_section("detect_plate")
        self.grey_value_treshold_1 = int(detect_plate_params["gvth_1"])
        self.grey_value_treshold_2 = int(detect_plate_params["gvth_2"])
        self.grey_value_treshold_3 = int(detect_plate_params["gvth_3"])
        self.grey_value_treshold_4 = int(detect_plate_params["gvth_4"])
        self.tolerable_discontinuity = int(detect_plate_params["tol_dis"])
        self.min_npix = int(detect_plate_params["min_npix"])
        self.max_npix = int(detect_plate_params["max_npix"])
        self.min_npix_x = int(detect_plate_params["min_npix_x"])
        self.max_npix_x = int(detect_plate_params["max_npix_x"])
        self.min_npix_y = int(detect_plate_params["min_npix_y"])
        self.max_npix_y = int(detect_plate_params["max_npix_y"])
        self.sum_of_grey = int(detect_plate_params["sum_grey"])
        self.size_of_crosses = int(detect_plate_params["size_cross"])
        self.sortgrid_radius = (
            int(pm.parameters.get("sortgrid", {}).get("radius", 0)) or 5
        )

        man_ori_params = pm.get_section("man_ori")
        nr = man_ori_params["nr"]
        for i in range(global_n_cam):
            for j in range(4):
                val = nr[i * 4 + j]
                setattr(self, f"img_{i + 1}_p{j + 1}", int(val))

        examine_params = pm.get_section("examine")
        self.Examine_Flag = bool(examine_params["Examine_Flag"])
        self.Combine_Flag = bool(examine_params["Combine_Flag"])

        orient_params = pm.get_section("orient")
        self.point_number_of_orientation = int(orient_params["pnfo"])
        self.cc = bool(orient_params["cc"])
        self.xh = bool(orient_params["xh"])
        self.yh = bool(orient_params["yh"])
        self.k1 = bool(orient_params["k1"])
        self.k2 = bool(orient_params["k2"])
        self.k3 = bool(orient_params["k3"])
        self.p1 = bool(orient_params["p1"])
        self.p2 = bool(orient_params["p2"])
        self.scale = bool(orient_params["scale"])
        self.shear = bool(orient_params["shear"])
        self.interf = bool(orient_params["interf"])

        dumbbell_params = pm.get_section("dumbbell")
        self.dumbbell_eps = dumbbell_params["dumbbell_eps"]
        self.dumbbell_scale = dumbbell_params["dumbbell_scale"]
        self.dumbbell_gradient_descent = dumbbell_params["dumbbell_gradient_descent"]
        self.dumbbell_penalty_weight = dumbbell_params["dumbbell_penalty_weight"]
        self.dumbbell_step = int(dumbbell_params["dumbbell_step"])
        self.dumbbell_niter = int(dumbbell_params["dumbbell_niter"])
        self.dumbbell_fixed_camera = int(
            dumbbell_params.get("dumbbell_fixed_camera", 0)
        )

        shaking_params = pm.get_section("shaking")
        self.shaking_first_frame = int(shaking_params["shaking_first_frame"])
        self.shaking_last_frame = int(shaking_params["shaking_last_frame"])
        self.shaking_max_num_points = int(shaking_params["shaking_max_num_points"])
        self.shaking_max_num_frames = int(shaking_params["shaking_max_num_frames"])
        self.shaking_tol_px = float(shaking_params.get("shaking_tol_px", 2.0))
        self.shaking_hold_cam = int(shaking_params.get("shaking_hold_cam", 0))

    def __init__(self, experiment: Experiment):
        HasTraits.__init__(self)
        self.experiment = experiment
        self._reload(experiment.get_n_cam(), experiment.pm)


# Experiment and Paramset classes moved to experiment.py for better separation of concerns
