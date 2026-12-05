from types import SimpleNamespace

from traits.api import (
    Bool,
    Button,
    Dict,
    Enum,
    Float,
    HasTraits,
    Instance,
    Int,
    List,
    Str,
)
from traitsui.api import (
    EnumEditor,
    Group,
    Handler,
    HGroup,
    InstanceEditor,
    Item,
    Tabbed,
    VGroup,
    View,
    spring,
)

from openptv2.config.parameter_models import (
    DEFAULT_SORTGRID_RADIUS,
    default,
    sortgrid_radius,
    splitter_warning,
)
from openptv2.plugins.params import shown_values, values_to_write
from openptv2.tracking_setup import (
    DIRECTION_LABELS,
    DIRECTIONS,
    TRACKER_LIMITS_NOTES,
    TRACKERS,
    TrackingLimits,
    TrackingSetup,
    apply_tracking_setup,
    resolve_tracking_setup,
)

from .experiment import Experiment
from .parameter_tips import cal_tip, tip
from .params_form import ParamsForm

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
    def close(self, info, is_ok):
        """OK with a value the chosen sequence method refuses keeps the dialog open and says which."""
        if is_ok:
            found = info.object.problems()
            if found:
                _show_problems("Main parameters", found)
                return False
        return True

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

            main_params.write_stage_methods()
            main_params.write_extra_keys()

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

            calib_params.write_planes()

            # Update orient.par
            if "orient" not in experiment.pm.parameters:
                experiment.pm.parameters["orient"] = {}
            experiment.pm.parameters["orient"].update(
                {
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
                    "dumbbell_penalty_weight": calib_params.dumbbell_penalty_weight,
                    "dumbbell_step": calib_params.dumbbell_step,
                    "dumbbell_fixed_camera": calib_params.dumbbell_fixed_camera,
                }
            )

            # Save all changes to the YAML file through the experiment
            experiment.save_active()
            print("Calibration parameters saved successfully!")


_SETUP_KEYS = ("postprocess", "holistic_rounds", "shared_correction", "epi_weight", "accel_gate")


_STAGE_PICKERS = ("detection", "correspondence")


def _plugins_dir(experiment):
    from pathlib import Path

    pm = getattr(experiment, "pm", None)
    yaml_path = getattr(pm, "yaml_path", None) if pm is not None else None
    return Path(yaml_path).parent / "plugins" if yaml_path else None


def _methods(stage: str, experiment) -> dict:
    """The methods offered for a stage: the built-ins, then the plugins installed as
    packages and those in the experiment's ``plugins/`` folder (beside the YAML)."""
    from openptv2.plugins import loader

    def listing(folder):
        return loader.tracking_methods(folder) if stage == "tracking" else loader.stage_methods(stage, folder)

    try:
        return listing(_plugins_dir(experiment))
    except Exception as exc:  # the dialog must open whatever a plugin folder holds
        print(f"Warning: could not list the {stage} plugins: {exc}")
        return listing(None)


def _picker_labels(methods: dict) -> dict:
    # TraitsUI sorts the labels and strips an "NN:" prefix: the order of `methods` is kept
    return {name: f"{i:02d}:{m.label}" for i, (name, m) in enumerate(methods.items())}


def _short_title(label: str) -> str:
    return label.split(" (")[0].split(":")[0].strip()


def _wrapped(text: str) -> str:
    import textwrap

    return textwrap.fill(text, 78) if text else ""


def _wrap_keep_indent(line: str, width: int = 90) -> str:
    import textwrap

    body = line.lstrip(" -")
    lead = line[: len(line) - len(body)]
    return textwrap.fill(body, width, initial_indent=lead, subsequent_indent=" " * len(lead))


def _as_int(value, default: int = 0) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return default


def _show_problems(title: str, found: list[str]) -> None:
    try:
        from pyface.api import error

        error(None, "Please correct:\n\n" + "\n".join(found), title=title)
    except Exception:  # no toolkit (a script): the console
        print(f"{title}: " + "; ".join(found))


class TrackHandler(Handler):
    def close(self, info, is_ok):
        """OK with a value the chosen tracker refuses keeps the dialog open and says which."""
        if is_ok:
            found = info.object.problems()
            if found:
                _show_problems("Tracking parameters", found)
                return False
        return True

    def closed(self, info, is_ok):
        if is_ok:
            info.object.save()


class Tracking_Params(HasTraits):
    """Tracking parameters: the tracker, the search box all trackers share, and the options of
    the chosen tracker, generated from what it declares (``Params``,
    docs/plans/2026-12-05-method-pickers-and-generated-forms.md). The dialog knows no tracker's
    options by name."""

    tracker = Enum(*TRACKERS)  # per experiment: the kept trackers, then its plugins (see __init__)
    tracker_labels = Dict()  # tracker -> "NN:label" for the picker; NN keeps the order
    tracker_help = Str()
    direction = Enum(*DIRECTIONS)
    align_4cam = Bool(False)
    limits = Instance(HasTraits)
    limits_note = Str()
    options = Instance(HasTraits)
    has_options = Bool(False)
    suggest = Button("Suggest from my data")
    preview = Button("Preview on a few frames")
    preview_frames = Int(5)
    preview_text = Str()
    has_preview = Bool(False)
    advice = Str()
    has_advice = Bool(False)

    def __init__(self, experiment: Experiment):
        super().__init__()
        self.experiment = experiment
        params = experiment.pm.parameters
        self._track = dict(experiment.pm.get_section("track"))  # a missing section names itself
        plugins = params.get("plugins")
        self._plugins = dict(plugins) if isinstance(plugins, dict) else {}
        self._forms: dict = {}
        self._shared_pass: bool | None = None  # what "Suggest from my data" advised for ptv.shared_pass

        self.methods = _methods("tracking", experiment)
        self.add_trait("tracker", Enum(*self.methods))
        self.tracker_labels = _picker_labels(self.methods)
        self.limits = ParamsForm(
            TrackingLimits, shown_values(TrackingLimits, self._track), title="Search box"
        )

        # one resolver for new and old YAMLs (docs/trackers.md)
        setup = resolve_tracking_setup(self._track, self._plugins)
        chosen = setup.tracker
        if chosen not in self.methods:
            if setup.custom:
                print(
                    f"Warning: tracking plugin {setup.tracker!r} is selected but not found in the "
                    f"experiment's plugins folder; showing {TRACKERS[0]!r}, which OK will save"
                )
            chosen = TRACKERS[0]
        self.direction = setup.direction
        self.align_4cam = setup.align_4cam
        self.tracker = chosen
        self._show(chosen)
        self.observe(lambda event: self._show(event.new), "tracker")

    def _shown_section(self, name: str) -> dict:
        """What a tracker's options are read from: its YAML section; for the kept trackers the
        ``track`` section with the tracker setup's reading of it (old spellings, nested keys)."""
        m = self.methods[name]
        if name in TRACKERS:
            setup = resolve_tracking_setup(self._track, self._plugins, name=name)
            declared = m.model.model_fields if m.model is not None else {}
            return {**self._track, **{k: getattr(setup, k) for k in _SETUP_KEYS if k in declared}}
        section = self.experiment.pm.parameters.get(m.section)
        return dict(section) if isinstance(section, dict) else {}

    def form_for(self, name: str) -> ParamsForm:
        """The options form of a tracker, made once per dialog: switching trackers back and forth
        keeps what was typed."""
        if name not in self._forms:
            m = self.methods[name]
            self._forms[name] = ParamsForm(
                m.model, shown_values(m.model, self._shown_section(name)), title=_short_title(m.label),
                empty_text="This tracker has no options of its own.",
            )
        return self._forms[name]

    def _show(self, name: str) -> None:
        if name not in getattr(self, "methods", {}):
            return
        self.options = self.form_for(name)
        self.has_options = self.methods[name].model is not None
        self.tracker_help = _wrapped(self.methods[name].description)
        self.limits_note = _wrapped(TRACKER_LIMITS_NOTES.get(
            name, "A custom tracker: its description says which of these limits it uses."))

    def _suggest_fired(self) -> None:
        self.advice = self.suggest_from_data()
        self.has_advice = True

    def suggest_from_data(self) -> str:
        """Measure this YAML's sequence results and choose the tracker and the extras the measurements
        call for (``openptv2.tracking_advice``, docs/trackers.md "Choosing"). Returns the explanation;
        the choices are put into the dialog and saved on OK."""
        from openptv2.pipeline.ptv import run_store_root
        from openptv2.storage import RunStore, find_existing_store
        from openptv2.tracking_advice import advise, describe_store, format_advice

        try:
            path = find_existing_store(run_store_root(self.experiment))
            store = RunStore(path, mode="r") if path is not None else None
            if store is None or not list(store.frames()):
                return "Run the sequence step first: the advice is measured on its results."
            seq = self.experiment.pm.parameters.get("sequence") or {}
            measured = describe_store(store, seq.get("first"), seq.get("last"))
        except Exception as exc:  # an old or partial store: say so, keep the dialog usable
            return f"Could not measure the sequence results: {exc}"
        advice = advise(measured)
        self.tracker = advice.tracker
        if "shared_correction" in self.options.values():
            self.options.shared_correction = advice.shared_correction
        self._shared_pass = advice.shared_pass
        lines = format_advice(advice).strip().splitlines()
        step = measured.step_mm
        if step == step and step > 0:
            bounds = self.limits.values()
            box = max(abs(float(bounds[k])) for k in ("dvxmin", "dvxmax", "dvymin", "dvymax", "dvzmin", "dvzmax"))
            lines.append(f"    - Typical step {step:.3g} mm/frame: a search box of about +-{3 * step:.2g} mm/frame "
                         f"(3 steps) or the largest real step; the largest bound is {box:g} now.")
        if measured.n_frames < 20:
            lines.append(f"    - Measured on {measured.n_frames} frames only: the numbers are rough; process more "
                         "frames for firmer advice.")
        lines.append("Put into this dialog: the tracker" + (", the shared-blob correction" if advice.tracker ==
                     "two_phase" else "") + " and the shared-blob pass (Main parameters). OK saves them.")
        return "\n".join(_wrap_keep_indent(line) for line in lines)

    def problems(self) -> list[str]:
        """What OK would refuse: values outside what the search box or the chosen tracker declares."""
        return self.limits.problems() + self.options.problems()

    def save(self) -> None:
        """Write the chosen tracker, the search box and the chosen tracker's options into the
        YAML and save it. An option the YAML does not have is written only if it was changed."""
        self.apply(self.experiment.pm.parameters)
        self.experiment.save_active()
        print("Tracking parameters saved successfully!")

    def _preview_fired(self) -> None:
        self.preview_text = self.preview_with_these_values()
        self.has_preview = True

    def preview_with_these_values(self) -> str:
        """Run the first frames with the dialog's values, without saving them (``openptv2.batch.preview``)."""
        import copy

        from openptv2.batch.preview import preview

        found = self.problems()
        if found:
            return "Not run: " + "; ".join(found)
        yaml_path = getattr(self.experiment.pm, "yaml_path", None)
        if yaml_path is None:
            return "Not run: save the parameters to a YAML file first."
        parameters = copy.deepcopy(self.experiment.pm.parameters)
        self.apply(parameters)
        try:
            return preview(yaml_path, self.preview_frames, parameters=parameters).text()
        except Exception as exc:  # the dialog stays open and says why
            return f"The preview failed: {exc}"

    def apply(self, parameters: dict) -> None:
        """Put the dialog's choices into ``parameters`` (a parameter file's content)."""
        pm = SimpleNamespace(parameters=parameters)
        if not isinstance(pm.parameters.get("track"), dict):
            pm.parameters["track"] = {}
        if not isinstance(pm.parameters.get("plugins"), dict):
            pm.parameters["plugins"] = {}
        track, plugins = pm.parameters["track"], pm.parameters["plugins"]
        name = self.tracker
        m = self.methods[name]
        values = self.form_for(name).values()
        kept = name in TRACKERS

        # what the chosen tracker does not declare stays as the YAML has it
        setup = TrackingSetup(
            tracker=name,
            direction=self.direction,
            align_4cam=bool(self.align_4cam),
            postprocess=bool(values.get("postprocess", track.get("postprocess", True))),
            holistic_rounds=_as_int(values.get("holistic_rounds", track.get("holistic_rounds", 0))),
            shared_correction=bool(values.get("shared_correction", track.get("shared_correction", False))),
            epi_weight=float(values.get("epi_weight", 0.0)),
            accel_gate=bool(values.get("accel_gate", False)),
            custom=not kept,
        )
        updates = {**track, **self.limits.values()}  # every run needs the search box: always written
        if kept:
            updates.update(values_to_write(m.model, track, values))
        t_dict, p_dict = apply_tracking_setup(setup, updates, plugins)
        track.update(t_dict)
        plugins.update(p_dict)
        if self._shared_pass is not None:  # advised by "Suggest from my data"
            if not isinstance(pm.parameters.get("ptv"), dict):
                pm.parameters["ptv"] = {}
            if bool(pm.parameters["ptv"].get("shared_pass", False)) != self._shared_pass:
                pm.parameters["ptv"]["shared_pass"] = self._shared_pass
        if not kept and m.model is not None:
            if not isinstance(pm.parameters.get(m.section), dict):
                pm.parameters[m.section] = {}
            section = pm.parameters[m.section]
            section.update(values_to_write(m.model, section, values))

    Tracking_Params_View = View(
        VGroup(  # one page, top to bottom (top-level groups would become tabs)
        VGroup(
            HGroup(
                Item(name="tracker", label="Tracker:", editor=EnumEditor(name="object.tracker_labels"),
                     tooltip=_wrapped("Which tracker links the 3D points of the frames into trajectories. "
                                      "Two-phase for real or noisy data, Fast 3D for exact (simulated) data, "
                                      "Trackcorr to reproduce the old OpenPTV. 'Suggest from my data' "
                                      "chooses from your points. [YAML: track.tracker]")),
                Item(name="suggest", show_label=False,
                     tooltip="Measure the points of the sequence step and choose the tracker and the "
                             "overlapping-particle options they call for (docs/trackers.md, 'Choosing')."),
            ),
            Item(name="tracker_help", style="readonly", show_label=False),
            Item(name="advice", style="readonly", show_label=False, visible_when="has_advice"),
            Item(name="direction", label="Direction:", editor=EnumEditor(values=dict(DIRECTION_LABELS)),
                 tooltip=_wrapped("Track forward in time only, or forward and then backward: the backward "
                                  "pass finds track starts the forward pass missed. Forward + backward is "
                                  "the default and gives better tracks. [YAML: track.direction]")),
            Item(name="align_4cam", label="Align 4-camera subsets",
                 tooltip="Align the points seen by 3 cameras onto those seen by all 4 before tracking "
                         "(fixes jumps from small calibration differences; all trackers)."),
            show_border=True,
            label="Method",
        ),
        VGroup(
            Item(name="limits_note", style="readonly", show_label=False),
            Item(name="limits", style="custom", show_label=False, editor=InstanceEditor()),
            show_border=True,
            label="How far a particle can move between frames (all trackers)",
        ),
        VGroup(
            Item(name="options", style="custom", show_label=False, editor=InstanceEditor()),
            show_border=True,
            label="Options of the chosen tracker",
            visible_when="has_options",
        ),
        VGroup(
            HGroup(
                Item(name="preview", show_label=False,
                     tooltip=_wrapped("Run the first frames of the sequence with the values shown here, without "
                                      "saving them. Only the stages a change affects run again; your results are "
                                      "not touched.")),
                Item(name="preview_frames", label="Frames:"),
            ),
            Item(name="preview_text", style="readonly", show_label=False, visible_when="has_preview"),
            show_border=True,
            label="Try it",
        ),
        ),
        buttons=["OK", "Cancel"],
        handler=TrackHandler(),
        resizable=True,
        title="Tracking Parameters",
    )


def _stage_group(stage: str, title: str, help_text: str) -> Group:
    """The picker of one stage (detection or correspondence) with the chosen method's options."""
    return Group(
        Item(name=f"{stage}_method", label="Method:", editor=EnumEditor(name=f"object.{stage}_labels"),
             tooltip=_wrapped(help_text)),
        Item(name=f"{stage}_help", style="readonly", show_label=False),
        Group(
            Item(name=f"{stage}_options", style="custom", show_label=False, editor=InstanceEditor()),
            label="Options of the chosen method",
            show_border=True,
            visible_when=f"{stage}_has_options",
        ),
        orientation="vertical",
        show_border=True,
        label=title,
    )


class Main_Params(HasTraits):
    # Sequence tab: the method (a sequence plugin) and its options, generated from what it declares
    detection_method = Enum("default")
    detection_labels = Dict()
    detection_help = Str()
    detection_options = Instance(HasTraits)
    detection_has_options = Bool(False)
    correspondence_method = Enum("default")
    correspondence_labels = Dict()
    correspondence_help = Str()
    correspondence_options = Instance(HasTraits)
    correspondence_has_options = Bool(False)

    # Panel 1: General
    Num_Cam = Int(label="Number of cameras: ", tooltip=tip("Num_Cam"))
    Accept_OnlyAllCameras = Bool(label="Accept only points seen from all cameras?", tooltip=tip("Accept_OnlyAllCameras"))
    pair_Flag = Bool(label="Include pairs", tooltip=tip("pair_Flag"))
    Triangulation = Enum(
        "lsq", "pairs", "weighted", label="3D from rays (lsq = nearest all rays)", tooltip=tip("Triangulation")
    )
    pair_enable_flag = True
    all_enable_flag = False
    # hp_enable_flag = Bool()
    negative_image_flag = Bool()
    Splitter = Bool(label="Split images into 4?", tooltip=tip("Splitter"))
    Splitter_Order = Str("0,1,3,2", label="Splitter view order (TL,TR,BL,BR)", tooltip=tip("Splitter_Order"))

    tiff_flag = Bool()
    imx = Int()
    imy = Int()
    pix_x = Float()
    pix_y = Float()
    chfield = Int()
    img_cal_name = List()

    fixp_name = Str()
    img_ori = List()

    Name_1_Image = Str(label="Name of 1. image", tooltip=tip("Name_1_Image"))
    Name_2_Image = Str(label="Name of 2. image", tooltip=tip("Name_2_Image"))
    Name_3_Image = Str(label="Name of 3. image", tooltip=tip("Name_3_Image"))
    Name_4_Image = Str(label="Name of 4. image", tooltip=tip("Name_4_Image"))
    Cali_1_Image = Str(label="Calibration data for 1. image", tooltip=tip("Cali_1_Image"))
    Cali_2_Image = Str(label="Calibration data for 2. image", tooltip=tip("Cali_2_Image"))
    Cali_3_Image = Str(label="Calibration data for 3. image", tooltip=tip("Cali_3_Image"))
    Cali_4_Image = Str(label="Calibration data for 4. image", tooltip=tip("Cali_4_Image"))

    Refr_Air = Float(label="Air (n):", tooltip=tip("Refr_Air"))
    Refr_Glass = Float(label="Glass (n):", tooltip=tip("Refr_Glass"))
    Refr_Water = Float(label="Water (n):", tooltip=tip("Refr_Water"))
    Thick_Glass = Float(label="Glass thickness (mm):", tooltip=tip("Thick_Glass"))

    # New panel 2: ImageProcessing
    HighPass = Bool(label="High pass filter", tooltip=tip("HighPass"))
    HighPass_Size = Int(label="High pass filter size (px)", tooltip=tip("HighPass_Size"))
    Gray_Tresh_1 = Int(label="1st image (0-255)", tooltip=tip("Gray_Tresh_1"))
    Gray_Tresh_2 = Int(label="2nd image (0-255)", tooltip=tip("Gray_Tresh_2"))
    Gray_Tresh_3 = Int(label="3rd image (0-255)", tooltip=tip("Gray_Tresh_3"))
    Gray_Tresh_4 = Int(label="4th image (0-255)", tooltip=tip("Gray_Tresh_4"))
    Min_Npix = Int(label="min npix (px)", tooltip=tip("Min_Npix"))
    Max_Npix = Int(label="max npix (px)", tooltip=tip("Max_Npix"))
    Min_Npix_x = Int(label="min npix x (px)", tooltip=tip("Min_Npix_x"))
    Max_Npix_x = Int(label="max npix x (px)", tooltip=tip("Max_Npix_x"))
    Min_Npix_y = Int(label="min npix y (px)", tooltip=tip("Min_Npix_y"))
    Max_Npix_y = Int(label="max npix y (px)", tooltip=tip("Max_Npix_y"))
    Sum_Grey = Int(label="Sum of grey (0-255 sum)", tooltip=tip("Sum_Grey"))
    Tol_Disc = Int(label="Tolerable discont. (grey)", tooltip=tip("Tol_Disc"))
    Size_Cross = Int(label="Size of crosses (px)", tooltip=tip("Size_Cross"))
    Subtr_Mask = Bool(label="Subtract mask", tooltip=tip("Subtr_Mask"))
    Base_Name_Mask = Str(label="Base name for the mask", tooltip=tip("Base_Name_Mask"))
    Negative = Bool(label="Negative images?", tooltip=tip("Negative"))

    # New panel 3: Sequence
    Seq_First = Int(label="First sequence image:", tooltip=tip("Seq_First"))
    Seq_Last = Int(label="Last sequence image:", tooltip=tip("Seq_Last"))
    Basename_1_Seq = Str(label="Basename for 1. sequence", tooltip=tip("Basename_1_Seq"))
    Basename_2_Seq = Str(label="Basename for 2. sequence", tooltip=tip("Basename_2_Seq"))
    Basename_3_Seq = Str(label="Basename for 3. sequence", tooltip=tip("Basename_3_Seq"))
    Basename_4_Seq = Str(label="Basename for 4. sequence", tooltip=tip("Basename_4_Seq"))
    Parallel_Preprocess = Bool(label="Parallel Pre-processing", tooltip=tip("Parallel_Preprocess"))
    Num_Workers = Int(label="Number of workers (0 for auto)", tooltip=tip("Num_Workers"))
    Result_Store = Str(label="Results store (.zarr)", tooltip=tip("Result_Store"))
    splitter_note = Str()

    # Panel 4: ObservationVolume
    Xmin = Float(label="Xmin (mm)", tooltip=tip("Xmin"))
    Xmax = Float(label="Xmax (mm)", tooltip=tip("Xmax"))
    Zmin1 = Float(label="Zmin (mm)", tooltip=tip("Zmin1"))
    Zmin2 = Float(label="Zmin (mm)", tooltip=tip("Zmin2"))
    Zmax1 = Float(label="Zmax (mm)", tooltip=tip("Zmax1"))
    Zmax2 = Float(label="Zmax (mm)", tooltip=tip("Zmax2"))

    # Panel 5: ParticleDetection
    Min_Corr_nx = Float(label="min corr for ratio nx", tooltip=tip("Min_Corr_nx"))
    Min_Corr_ny = Float(label="min corr for ratio ny", tooltip=tip("Min_Corr_ny"))
    Min_Corr_npix = Float(label="min corr for ratio npix", tooltip=tip("Min_Corr_npix"))
    Sum_gv = Float(label="sum of gv", tooltip=tip("Sum_gv"))
    Min_Weight_corr = Float(label="min for weighted correlation", tooltip=tip("Min_Weight_corr"))
    Tol_Band = Float(label="eps0, epipolar band (mm)", tooltip=tip("Tol_Band"))
    Candidate_Limit = Int(label="Epipolar candidates per dot (0 = all)", tooltip=tip("Candidate_Limit"))
    Shared_Pass = Bool(label="Shared-blob second pass (recover overlapping particles)", tooltip=tip("Shared_Pass"))
    Light_Check = Bool(label="Light check on 3-cam points (drop ghosts)", tooltip=tip("Light_Check"))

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
            Item(name="HighPass"),
            Item(name="HighPass_Size", enabled_when="HighPass"),
            Item(name="Negative"),
            orientation="horizontal",
        ),
        orientation="vertical",
        show_border=True,
        label="Particle recognition",
    )

    Group4 = Group(
        _stage_group("detection", "Detection: find the particles",
                     "How the particles are found in the camera images of each frame. Standard for tracer "
                     "particles (also with splitter cameras); others for bubbles or masked objects; 'Keep' to "
                     "match particles already in the store. [YAML: plugins.selected_detection]"),
        _stage_group("correspondence", "Correspondence: match the cameras",
                     "How the particles of the cameras are matched into 3D positions. [YAML: "
                     "plugins.selected_correspondence]"),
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
        Group(Item(name="Result_Store")),
        label="Sequence",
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
                Item(name="Candidate_Limit"),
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
        VGroup(
            Item(name="splitter_note", style="readonly", show_label=False, visible_when="splitter_note != ''"),
            Tabbed(Group1, Group2, Group3, Group4, Group5, Group6),
        ),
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
        limit = criteria_params.get("candidate_limit", default("criteria", "candidate_limit"))
        self.Candidate_Limit = 0 if limit is None else int(limit)
        self.HighPass_Size = int(ptv_params.get("highpass_size", default("ptv", "highpass_size")))
        self.Result_Store = str((pm.parameters.get("output") or {}).get("store", default("output", "store")))

        masking_params = pm.get_section("masking")
        self.Subtr_Mask = masking_params["mask_flag"]
        self.Base_Name_Mask = masking_params["mask_base_name"]

    def __init__(self, experiment: Experiment):
        HasTraits.__init__(self)
        self.experiment = experiment
        self._reload(experiment.get_n_cam(), experiment.pm)
        self._init_stage_methods()
        self._show_splitter_note()
        self.observe(lambda event: self._show_splitter_note(), "Splitter")

    def _show_splitter_note(self) -> None:
        parameters = self.experiment.pm.parameters
        self.splitter_note = _wrapped(splitter_warning(
            {"ptv": {"splitter": self.Splitter}, "cal_ori": parameters.get("cal_ori")}))

    def problems(self) -> list[str]:
        """What OK refuses, in the dialog and in the sequence method's options."""
        found = [p for stage in _STAGE_PICKERS for p in getattr(self, f"{stage}_options").problems()]
        if self.Candidate_Limit == 1 or self.Candidate_Limit < 0:
            found.append("Epipolar candidates per dot: 0 (all) or at least 2")
        if self.HighPass_Size < 1:
            found.append("High pass filter size: at least 1 px")
        if not self.Result_Store.strip().endswith(".zarr"):
            found.append("Results store: a name ending in .zarr")
        return found

    def write_extra_keys(self) -> None:
        """The keys with a default: written when the YAML has them or the value differs."""
        params = self.experiment.pm.parameters
        for section, key, value in (
            ("criteria", "candidate_limit", self.Candidate_Limit or None),
            ("ptv", "highpass_size", self.HighPass_Size),
            ("output", "store", self.Result_Store.strip()),
        ):
            values = params.get(section) or {}
            if key in values or value != default(section, key):
                params[section] = {**values, key: value}

    def _init_stage_methods(self) -> None:
        """The detection and correspondence pickers: the methods offered (built-ins, then plugins)
        and the YAML's choice (``plugins.selected_detection`` / ``selected_correspondence``)."""
        plugins = self.experiment.pm.parameters.get("plugins")
        plugins = plugins if isinstance(plugins, dict) else {}
        old = plugins.get("selected_sequence")  # an old name without translation: OK replaces it
        if old is not None:
            print(f"Warning: plugins.selected_sequence {old!r} is an old combined sequence plugin, which no "
                  "longer runs; choose the detection and correspondence methods, then OK")
        self.stage_methods: dict = {}
        self._stage_forms: dict = {}
        self._stage_shown: dict = {}
        for stage in _STAGE_PICKERS:
            methods = _methods(stage, self.experiment)
            self.stage_methods[stage] = methods
            self.add_trait(f"{stage}_method", Enum(*methods))
            setattr(self, f"{stage}_labels", _picker_labels(methods))
            saved = str(plugins.get(f"selected_{stage}") or "default")
            chosen = saved if saved in methods else "default"
            if chosen != saved:
                print(f"Warning: {stage} plugin {saved!r} is selected but not found; showing the standard "
                      "method, which OK will save")
            self._stage_shown[stage] = chosen if chosen == saved and old is None else None
            setattr(self, f"{stage}_method", chosen)
            self._show_stage(stage, chosen)
            self.observe(lambda event, stage=stage: self._show_stage(stage, event.new), f"{stage}_method")

    def stage_form_for(self, stage: str, name: str) -> ParamsForm:
        if (stage, name) not in self._stage_forms:
            m = self.stage_methods[stage][name]
            section = self.experiment.pm.parameters.get(m.section)
            self._stage_forms[stage, name] = ParamsForm(
                m.model, shown_values(m.model, section if isinstance(section, dict) else {}),
                title=_short_title(m.label),
            )
        return self._stage_forms[stage, name]

    def _show_stage(self, stage: str, name: str) -> None:
        methods = getattr(self, "stage_methods", {}).get(stage, {})
        if name not in methods:
            return
        setattr(self, f"{stage}_options", self.stage_form_for(stage, name))
        setattr(self, f"{stage}_has_options", methods[name].model is not None)
        setattr(self, f"{stage}_help", _wrapped(methods[name].description))

    def write_stage_methods(self) -> None:
        """Put the chosen methods and their options into the parameters (saved with the rest): a
        choice when it changed, an option when the YAML has it or it changed."""
        params = self.experiment.pm.parameters
        for stage in _STAGE_PICKERS:
            name = getattr(self, f"{stage}_method")
            if name != self._stage_shown[stage]:
                if not isinstance(params.get("plugins"), dict):
                    params["plugins"] = {}
                params["plugins"]["selected_detection"] = self.detection_method
                params["plugins"]["selected_correspondence"] = self.correspondence_method
                params["plugins"].pop("selected_sequence", None)
            m = self.stage_methods[stage][name]
            if m.model is not None:
                section = params.get(m.section)
                section = section if isinstance(section, dict) else {}
                changed = values_to_write(m.model, section, self.stage_form_for(stage, name).values())
                if changed:
                    params[m.section] = {**section, **changed}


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
    _cal_splitter = Bool(label="Split calibration image into 4?", tooltip=cal_tip("_cal_splitter"))

    # images data
    cam_1 = Str(label="Calibration picture camera 1", tooltip=cal_tip("cam_1"))
    cam_2 = Str(label="Calibration picture camera 2", tooltip=cal_tip("cam_2"))
    cam_3 = Str(label="Calibration picture camera 3", tooltip=cal_tip("cam_3"))
    cam_4 = Str(label="Calibration picture camera 4", tooltip=cal_tip("cam_4"))
    ori_cam_1 = Str(label="Orientation data picture camera 1", tooltip=cal_tip("ori_cam_1"))
    ori_cam_2 = Str(label="Orientation data picture camera 2", tooltip=cal_tip("ori_cam_2"))
    ori_cam_3 = Str(label="Orientation data picture camera 3", tooltip=cal_tip("ori_cam_3"))
    ori_cam_4 = Str(label="Orientation data picture camera 4", tooltip=cal_tip("ori_cam_4"))

    fixp_name = Str(label="File of Coordinates on plate", tooltip=cal_tip("fixp_name"))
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
        Item(name="_cal_splitter"),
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

    h_image_size = Int(label="Image size horizontal", tooltip=cal_tip("h_image_size"))
    v_image_size = Int(label="Image size vertical", tooltip=cal_tip("v_image_size"))
    h_pixel_size = Float(label="Pixel size horizontal", tooltip=cal_tip("h_pixel_size"))
    v_pixel_size = Float(label="Pixel size vertical", tooltip=cal_tip("v_pixel_size"))

    grey_value_treshold_1 = Int(label="First Image", tooltip=cal_tip("grey_value_treshold_1"))
    grey_value_treshold_2 = Int(label="Second Image (0-255)", tooltip=cal_tip("grey_value_treshold_2"))
    grey_value_treshold_3 = Int(label="Third Image (0-255)", tooltip=cal_tip("grey_value_treshold_3"))
    grey_value_treshold_4 = Int(label="Forth Image (0-255)", tooltip=cal_tip("grey_value_treshold_4"))
    tolerable_discontinuity = Int(label="Tolerable discont. (grey)", tooltip=cal_tip("tolerable_discontinuity"))
    min_npix = Int(label="min npix (px)", tooltip=cal_tip("min_npix"))
    min_npix_x = Int(label="min npix in x (px)", tooltip=cal_tip("min_npix_x"))
    min_npix_y = Int(label="min npix in y (px)", tooltip=cal_tip("min_npix_y"))
    max_npix = Int(label="max npix (px)", tooltip=cal_tip("max_npix"))
    max_npix_x = Int(label="max npix in x (px)", tooltip=cal_tip("max_npix_x"))
    max_npix_y = Int(label="max npix in y (px)", tooltip=cal_tip("max_npix_y"))
    sum_of_grey = Int(label="Sum of grey (0-255 sum)", tooltip=cal_tip("sum_of_grey"))
    size_of_crosses = Int(label="Size of crosses (px)", tooltip=cal_tip("size_of_crosses"))
    sortgrid_radius = Int(DEFAULT_SORTGRID_RADIUS, label="Sortgrid search radius (px)",
                          tooltip=cal_tip("sortgrid_radius"))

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
    img_1_p1 = Int(label="P1", tooltip=cal_tip("img_1_p1"))
    img_1_p2 = Int(label="P2", tooltip=cal_tip("img_1_p2"))
    img_1_p3 = Int(label="P3", tooltip=cal_tip("img_1_p3"))
    img_1_p4 = Int(label="P4", tooltip=cal_tip("img_1_p4"))
    img_2_p1 = Int(label="P1", tooltip=cal_tip("img_2_p1"))
    img_2_p2 = Int(label="P2", tooltip=cal_tip("img_2_p2"))
    img_2_p3 = Int(label="P3", tooltip=cal_tip("img_2_p3"))
    img_2_p4 = Int(label="P4", tooltip=cal_tip("img_2_p4"))
    img_3_p1 = Int(label="P1", tooltip=cal_tip("img_3_p1"))
    img_3_p2 = Int(label="P2", tooltip=cal_tip("img_3_p2"))
    img_3_p3 = Int(label="P3", tooltip=cal_tip("img_3_p3"))
    img_3_p4 = Int(label="P4", tooltip=cal_tip("img_3_p4"))
    img_4_p1 = Int(label="P1", tooltip=cal_tip("img_4_p1"))
    img_4_p2 = Int(label="P2", tooltip=cal_tip("img_4_p2"))
    img_4_p3 = Int(label="P3", tooltip=cal_tip("img_4_p3"))
    img_4_p4 = Int(label="P4", tooltip=cal_tip("img_4_p4"))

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

    Examine_Flag = Bool(False, label="Calibrate with different Z", tooltip=cal_tip("Examine_Flag"))
    Combine_Flag = Bool(False, label="Combine preprocessed planes", tooltip=cal_tip("Combine_Flag"))
    plane_names = Str(label="Plane file names (comma separated)", tooltip=cal_tip("plane_names"))
    splitter_note = Str()

    cc = Bool(False, label="cc", tooltip=cal_tip("cc"))
    xh = Bool(False, label="xh", tooltip=cal_tip("xh"))
    yh = Bool(False, label="yh", tooltip=cal_tip("yh"))
    k1 = Bool(False, label="k1", tooltip=cal_tip("k1"))
    k2 = Bool(False, label="k2", tooltip=cal_tip("k2"))
    k3 = Bool(False, label="k3", tooltip=cal_tip("k3"))
    p1 = Bool(False, label="p1", tooltip=cal_tip("p1"))
    p2 = Bool(False, label="p2", tooltip=cal_tip("p2"))
    scale = Bool(False, label="scale", tooltip=cal_tip("scale"))
    shear = Bool(False, label="shear", tooltip=cal_tip("shear"))
    interf = Bool(False, label="interf (fit glass-interface tilt)", tooltip=cal_tip("interf"))

    Group4_0 = Group(
        Item(name="Examine_Flag"), Item(name="Combine_Flag"),
        Item(name="plane_names", enabled_when="Combine_Flag"), show_border=True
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

    dumbbell_eps = Float(label="dumbbell epsilon (mm)", tooltip=cal_tip("dumbbell_eps"))
    dumbbell_scale = Float(label="dumbbell scale (mm)", tooltip=cal_tip("dumbbell_scale"))
    dumbbell_penalty_weight = Float(label="weight for dumbbell penalty", tooltip=cal_tip("dumbbell_penalty_weight"))
    dumbbell_step = Int(label="step size through sequence", tooltip=cal_tip("dumbbell_step"))
    dumbbell_fixed_camera = Int(label="fixed camera (0=auto)", tooltip=cal_tip("dumbbell_fixed_camera"))

    Group5 = HGroup(
        VGroup(
            Item(name="dumbbell_eps"),
            Item(name="dumbbell_scale"),
            Item(name="dumbbell_penalty_weight"),
            Item(name="dumbbell_step"),
            Item(name="dumbbell_fixed_camera"),
        ),
        spring,
        label="Dumbbell calibration parameters",
        show_border=True,
    )

    shaking_first_frame = Int(label="shaking first frame", tooltip=cal_tip("shaking_first_frame"))
    shaking_last_frame = Int(label="shaking last frame", tooltip=cal_tip("shaking_last_frame"))
    shaking_max_num_points = Int(label="shaking max num points", tooltip=cal_tip("shaking_max_num_points"))
    shaking_max_num_frames = Int(label="shaking max num frames", tooltip=cal_tip("shaking_max_num_frames"))
    shaking_tol_px = Float(2.0, label="match tolerance (px)", tooltip=cal_tip("shaking_tol_px"))
    shaking_hold_cam = Int(0, label="held camera (0=auto, 1..N=cam)", tooltip=cal_tip("shaking_hold_cam"))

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
        VGroup(
            Item(name="splitter_note", style="readonly", show_label=False, visible_when="splitter_note != ''"),
            Tabbed(Group1, Group2, Group3, Group4, Group5, Group6),
        ),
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
        self.sortgrid_radius = sortgrid_radius(pm.parameters)

        man_ori_params = pm.get_section("man_ori")
        nr = man_ori_params["nr"]
        for i in range(global_n_cam):
            for j in range(4):
                val = nr[i * 4 + j]
                setattr(self, f"img_{i + 1}_p{j + 1}", int(val))

        examine_params = pm.get_section("examine")
        self.Examine_Flag = bool(examine_params["Examine_Flag"])
        self.Combine_Flag = bool(examine_params["Combine_Flag"])
        planes = pm.parameters.get("multi_planes") or {}
        names = list(planes.get("plane_name") or [])[: planes.get("n_planes") or None]
        self.plane_names = ", ".join(str(n) for n in names)

        orient_params = pm.get_section("orient")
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
        self.dumbbell_penalty_weight = dumbbell_params["dumbbell_penalty_weight"]
        self.dumbbell_step = int(dumbbell_params["dumbbell_step"])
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
        self._show_splitter_note()
        self.observe(lambda event: self._show_splitter_note(), "_cal_splitter")

    def _show_splitter_note(self) -> None:
        self.splitter_note = _wrapped(splitter_warning(
            {"ptv": self.experiment.pm.parameters.get("ptv"), "cal_ori": {"cal_splitter": self._cal_splitter}}))

    def write_planes(self) -> None:
        """multi_planes from the list of names (its count is the list's length)."""
        params = self.experiment.pm.parameters
        names = [n.strip() for n in self.plane_names.split(",") if n.strip()]
        section = params.get("multi_planes") or {}
        if names or section:
            params["multi_planes"] = {**section, "n_planes": len(names), "plane_name": names}


# Experiment and Paramset classes moved to experiment.py for better separation of concerns
