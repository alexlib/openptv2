"""The parameter models: the one place where a YAML key has a default.

The rule:

- The experiment YAML is the truth. What it says is what a run uses.
- A key listed in a section's ``run_requires`` depends on the rig or the data (image size, search
  box, thresholds). A run never invents it: reading it with :func:`require` fails and names the
  key. The values below for such keys are only what a new experiment or an empty dialog starts
  with; they reach a run only after they are written into the YAML.
- Every other key has exactly one default, the one declared here (or, for a plugin's own
  options, in its ``Params``). Code reads it with :func:`default`, never with its own literal.

tests/unit/test_one_source_of_defaults.py enforces both.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError, model_validator

# Sortgrid (calibration only): how far [px] a detected dot of the calibration target may be from
# the projected position of its known point. Not used for particle images. 10: the matches stop
# growing at 8-10 px on test_cavity and test_splitter with a converged calibration, and a radius
# above about half the dot spacing (here 24-38 px) lets two known points take one dot.
DEFAULT_SORTGRID_RADIUS = 10


class SectionModel(BaseModel):
    """Base for all parameter sections.

    extra="allow" so normalizing a YAML through the model (ParameterManager
    .from_yaml) can never silently drop keys the models don't know about.
    """

    model_config = {"extra": "allow"}

    #: keys a run cannot do without: they have no usable default (see the module docstring)
    run_requires: ClassVar[tuple[str, ...]] = ()


class CalOriParams(SectionModel):
    run_requires: ClassVar[tuple[str, ...]] = ("fixp_name", "img_cal_name", "img_ori")

    chfield: int = 0
    fixp_name: str = ""
    img_cal_name: list[str] = []
    img_ori: list[str] = []
    pair_flag: bool = False
    tiff_flag: bool = True
    cal_splitter: bool = False

    @model_validator(mode="after")
    def img_lists_non_empty(self) -> "CalOriParams":
        if not self.img_cal_name:
            raise ValueError("cal_ori.img_cal_name must not be empty")
        if not self.img_ori:
            raise ValueError("cal_ori.img_ori must not be empty")
        if len(self.img_cal_name) != len(self.img_ori):
            raise ValueError("cal_ori.img_cal_name and img_ori must have equal length")
        return self


class CriteriaParams(SectionModel):
    run_requires: ClassVar[tuple[str, ...]] = (
        "X_lay", "Zmin_lay", "Zmax_lay", "eps0", "cn", "cnx", "cny", "csumg", "corrmin")

    X_lay: list[float] = [-40.0, 40.0]
    Zmax_lay: list[float] = [20.0, 20.0]
    Zmin_lay: list[float] = [-20.0, -20.0]
    cn: float = 0.02
    cnx: float = 0.02
    cny: float = 0.02
    corrmin: float = 33.0
    csumg: float = 0.02
    eps0: float = 0.05
    # epipolar candidates kept per target and camera pair, the best by
    # corr/dist; None: all (see algorithms.correspondences.set_candidate_limit)
    candidate_limit: int | None = 200

    @model_validator(mode="after")
    def candidate_limit_at_least_two(self) -> "CriteriaParams":
        if self.candidate_limit is not None and self.candidate_limit < 2:
            raise ValueError(
                f"criteria.candidate_limit must be at least 2 or null, got {self.candidate_limit}"
            )
        return self


class DetectPlateParams(SectionModel):
    run_requires: ClassVar[tuple[str, ...]] = (
        "gvth_1", "gvth_2", "gvth_3", "gvth_4", "min_npix", "max_npix", "min_npix_x", "max_npix_x",
        "min_npix_y", "max_npix_y", "sum_grey", "tol_dis")

    gvth_1: int = 10
    gvth_2: int = 10
    gvth_3: int = 10
    gvth_4: int = 10
    max_npix: int = 400
    max_npix_x: int = 50
    max_npix_y: int = 50
    min_npix: int = 25
    min_npix_x: int = 5
    min_npix_y: int = 5
    size_cross: int = 3
    sum_grey: int = 100
    tol_dis: int = 500


class DumbbellParams(SectionModel):
    dumbbell_eps: float = 3.0
    dumbbell_penalty_weight: float = 1.0
    dumbbell_scale: float = 25.0
    dumbbell_step: int = 1
    dumbbell_fixed_camera: int = 0


class ExamineParams(SectionModel):
    Combine_Flag: bool = False
    Examine_Flag: bool = False


class ManOriParams(SectionModel):
    nr: list[int] = []


class MultiPlanesParams(SectionModel):
    n_planes: int = 0
    plane_name: list[str] = []


class OrientParams(SectionModel):
    cc: int = 0
    interf: int = 0
    k1: int = 0
    k2: int = 0
    k3: int = 0
    p1: int = 0
    p2: int = 0
    scale: int = 0
    shear: int = 0
    xh: int = 0
    yh: int = 0


class PftVersionParams(SectionModel):
    Existing_Target: int = 0


class PtvParams(SectionModel):
    run_requires: ClassVar[tuple[str, ...]] = (
        "imx", "imy", "pix_x", "pix_y", "hp_flag", "allcam_flag", "tiff_flag", "chfield",
        "mmp_n1", "mmp_n2", "mmp_n3", "mmp_d", "img_cal")

    allcam_flag: bool = False
    pair_flag: bool = False
    triangulation: str = "lsq"
    chfield: int = 0
    hp_flag: bool = True
    img_cal: list[str] = []
    img_name: list[str] = []
    imx: int = 1280
    imy: int = 1024
    mmp_d: float = 6.0
    mmp_n1: float = 1.0
    mmp_n2: float = 1.33
    mmp_n3: float = 1.46
    pix_x: float = 0.012
    pix_y: float = 0.012
    tiff_flag: bool = True
    splitter: bool = False
    # Mapping from image quadrant (TL, TR, BL, BR) to camera index when
    # splitter mode is on. The historical hardware default is [0, 1, 3, 2].
    splitter_order: list[int] = [0, 1, 3, 2]
    shared_pass: bool | float = False
    light_check: bool | float = False
    highpass_size: int = 25  # box [px] of the high-pass filter (hp_flag)
    negative: bool = False  # dark particles on a bright background
    parallel_preprocess: bool = False
    num_workers: int = 0  # 0: as many as the computer has


class SequenceParams(SectionModel):
    run_requires: ClassVar[tuple[str, ...]] = ("first", "last", "base_name")

    base_name: list[str] = []
    first: int = 0
    last: int = 0


class ShakingParams(SectionModel):
    shaking_first_frame: int = 0
    shaking_last_frame: int = 0
    shaking_max_num_frames: int = 5
    shaking_max_num_points: int = 400
    shaking_tol_px: float = 2.0
    shaking_hold_cam: int = 0  # 0: automatic


class SortGridParams(SectionModel):
    radius: int = DEFAULT_SORTGRID_RADIUS  # calibration only; 0 = the default


class TargRecParams(SectionModel):
    run_requires: ClassVar[tuple[str, ...]] = (
        "gvthres", "disco", "nnmin", "nnmax", "nxmin", "nxmax", "nymin", "nymax", "sumg_min")

    cr_sz: int = 2
    disco: int = 100
    gvthres: list[int] = []
    nnmax: int = 500
    nnmin: int = 4
    nxmax: int = 100
    nxmin: int = 2
    nymax: int = 100
    nymin: int = 2
    sumg_min: int = 150


class TrackParams(SectionModel):
    # the search box: it depends on the flow, so a run never assumes it
    run_requires: ClassVar[tuple[str, ...]] = (
        "dvxmin", "dvxmax", "dvymin", "dvymax", "dvzmin", "dvzmax", "angle", "dacc")

    # the tracker setup (docs/trackers.md)
    tracker: str = "two_phase"      # two_phase | trackcorr | fast_3d
    direction: str = "both"         # forward | both
    align_4cam: bool = False        # align 3-cam subsets onto 4-cam gauge (all trackers)
    holistic_rounds: int = 0        # merged-blob loop (two_phase); 0 = off
    shared_correction: bool = False  # re-estimate points in shared blobs (two_phase)
    angle: float = 120.0
    dacc: float = 5.5
    dvxmax: float = 15.5
    dvxmin: float = -15.5
    dvymax: float = 15.5
    dvymin: float = -15.5
    dvzmax: float = 15.5
    dvzmin: float = -15.5
    flagNewParticles: bool = True  # trackcorr: add particles where it predicts one
    postprocess: bool = True
    leaf_weight: float = 1.0
    vfc_mode: str = "off"
    vfc_radius: float = 10.0
    vfc_min_neighbors: int = 3
    vfc_gate: float | None = None
    vfc_post_min_tol: float = 0.5
    vfc_bootstrap: bool = False
    vfc_affine: bool = False


class MaskingParams(SectionModel):
    mask_flag: bool = False
    mask_base_name: str = ""
    # the median background (openptv2.background): built from the run's own frames, subtracted before detection
    median_background: bool = False
    background_frames: int = 60
    background_percentile: float = 50.0
    background_allow_few_frames: bool = False


class PluginsParams(SectionModel):
    available_tracking: list[str] = ["default"]
    available_detection: list[str] = ["default"]
    available_correspondence: list[str] = ["default"]
    selected_tracking: str = "default"
    selected_detection: str = "default"
    selected_correspondence: str = "default"


class ManOriPoint(SectionModel):
    x: float
    y: float


class ManOriCamera(SectionModel):
    point_1: ManOriPoint = ManOriPoint(x=0.0, y=0.0)
    point_2: ManOriPoint = ManOriPoint(x=0.0, y=0.0)
    point_3: ManOriPoint = ManOriPoint(x=0.0, y=0.0)
    point_4: ManOriPoint = ManOriPoint(x=0.0, y=0.0)


class OutputParams(SectionModel):
    # the run's store, relative to the YAML's folder (absolute allowed);
    # docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decisions 1-3
    store: str = "res/run.zarr"

    @model_validator(mode="after")
    def store_is_zarr(self) -> "OutputParams":
        if not self.store.endswith(".zarr"):
            raise ValueError(f"output.store must name a .zarr store, got {self.store!r}")
        return self


class InputParams(SectionModel):
    # the store whose sequence results (targets, correspondences) a tracking
    # run of this YAML starts from, copied into output.store first; relative
    # to the YAML's folder (absolute allowed). None: output.store's own.
    store: str | None = None

    @model_validator(mode="after")
    def store_is_zarr(self) -> "InputParams":
        if self.store is not None and not self.store.endswith(".zarr"):
            raise ValueError(f"input.store must name a .zarr store, got {self.store!r}")
        return self


class AllParams(SectionModel):
    num_cams: int
    cal_ori: CalOriParams | None = None
    criteria: CriteriaParams = CriteriaParams()
    detect_plate: DetectPlateParams = DetectPlateParams()
    dumbbell: DumbbellParams = DumbbellParams()
    examine: ExamineParams = ExamineParams()
    man_ori: ManOriParams = ManOriParams()
    multi_planes: MultiPlanesParams = MultiPlanesParams()
    orient: OrientParams = OrientParams()
    pft_version: PftVersionParams = PftVersionParams()
    ptv: PtvParams = PtvParams()
    sequence: SequenceParams = SequenceParams()
    shaking: ShakingParams = ShakingParams()
    sortgrid: SortGridParams = SortGridParams()
    targ_rec: TargRecParams = TargRecParams()
    track: TrackParams = TrackParams()
    masking: MaskingParams = MaskingParams()
    plugins: PluginsParams = PluginsParams()
    output: OutputParams = OutputParams()
    input: InputParams | None = None
    man_ori_coordinates: dict[str, Any] = {}

    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def validate_physics_and_ranges(self) -> "AllParams":
        n = self.num_cams
        if n is not None and n <= 0:
            raise ValueError(f"num_cams must be positive, got {n}")
        if self.ptv.pix_x <= 0 or self.ptv.pix_y <= 0:
            raise ValueError("ptv pixel sizes (pix_x, pix_y) must be positive")
        if self.ptv.imx <= 0 or self.ptv.imy <= 0:
            raise ValueError("ptv image dimensions (imx, imy) must be positive")
        if self.ptv.mmp_n1 <= 0 or self.ptv.mmp_n2 <= 0 or self.ptv.mmp_n3 <= 0:
            raise ValueError(
                "ptv refractive indices (mmp_n1, mmp_n2, mmp_n3) must be positive"
            )
        if self.sequence.first > self.last_frame_or_zero():
            raise ValueError(
                f"sequence first frame ({self.sequence.first}) > last frame ({self.sequence.last})"
            )
        return self

    def last_frame_or_zero(self) -> int:
        return self.sequence.last if self.sequence.last != 0 else self.sequence.first

    @model_validator(mode="after")
    def cam_list_lengths(self) -> "AllParams":
        n = self.num_cams
        if n and self.ptv.img_name and len(self.ptv.img_name) != n:
            raise ValueError(
                f"ptv.img_name length {len(self.ptv.img_name)} != num_cams {n}"
            )
        if (
            n
            and self.cal_ori
            and self.cal_ori.img_cal_name
            and len(self.cal_ori.img_cal_name) != n
        ):
            raise ValueError(
                f"cal_ori.img_cal_name length {len(self.cal_ori.img_cal_name)} != num_cams {n}"
            )
        return self


def section_models() -> dict[str, type[SectionModel]]:
    """YAML section name -> its model."""
    out: dict[str, type[SectionModel]] = {}
    for name, field in AllParams.model_fields.items():
        for a in getattr(field.annotation, "__args__", (field.annotation,)):
            if isinstance(a, type) and issubclass(a, SectionModel):
                out[name] = a
    return out


def default(section: str, key: str) -> Any:
    """The default of an optional key. A required key has none: asking for it is a bug."""
    model = section_models()[section]
    if key in model.run_requires:
        raise KeyError(f"{section}.{key} is required in the YAML; it has no default")
    return model.model_fields[key].get_default(call_default_factory=True)


class MissingParameters(KeyError, ValueError):
    """The YAML lacks keys a run needs. (Both a KeyError and a ValueError: older callers catch either.)"""

    def __str__(self) -> str:
        return str(self.args[0])


def require(section: str, values: Mapping[str, Any] | None, keys: tuple[str, ...] | None = None) -> Mapping[str, Any]:
    """``values`` (the YAML section), if it has every required key; else :class:`MissingParameters`."""
    keys = section_models()[section].run_requires if keys is None else keys
    missing = [k for k in keys if (values or {}).get(k) is None]
    if missing:
        raise MissingParameters(
            f"Missing required {section} parameters: " + ", ".join(f"{section}.{k}" for k in missing)
            + " (set them in the parameter dialogs or the YAML)")
    return values or {}


class InvalidParameters(ValueError):
    """The YAML holds a value the parameter models refuse."""


def validate_yaml(data: Any, where: Any) -> AllParams:
    """The validated model of a YAML's content; :class:`InvalidParameters` naming every bad key."""
    try:
        return AllParams.model_validate(data)
    except ValidationError as exc:
        lines = [f"  {'.'.join(str(p) for p in e['loc']) or 'file'}: {e['msg']}" for e in exc.errors()]
        raise InvalidParameters(f"{where} is not a valid parameter file:\n" + "\n".join(lines)) from exc


#: names the old combined "sequence" stage was selected by -> the detection method each meant
#: (all of them used what is now the standard correspondence)
OLD_SEQUENCE_NAMES = {
    "default": "default", "splitter_sequence": "default", "ext_sequence_splitter": "default",
    "bubble_sequence": "bubble", "bubble": "bubble", "bubble_detection": "bubble", "ext_sequence_bubble": "bubble",
    "contour_sequence": "contour", "ext_sequence_contour": "contour",
    "rembg_sequence": "rembg", "ext_sequence_rembg": "rembg",
    "rembg_contour_sequence": "rembg_contour", "ext_sequence_rembg_contour": "rembg_contour",
}


def detection_for_old_sequence(name: str, parameters: Mapping[str, Any]) -> str:
    """The detection method an old sequence name meant; ValueError says why there is none."""
    if name in ("splitter_sequence", "ext_sequence_splitter") and not (parameters.get("ptv") or {}).get("splitter"):
        raise ValueError(
            f"sequence plugin {name!r} is for splitter cameras, but ptv.splitter is off: turn the splitter on "
            "(Main parameters, General), or select the standard detection ('default')")
    if name not in OLD_SEQUENCE_NAMES:
        raise ValueError(
            f"{name!r} is an old combined sequence plugin. openptv2 runs detection and correspondence "
            "separately: give the plugin a Detection class (do_detection) and, if it matches cameras its own way, "
            "a Correspondence class (do_correspondence), then select it with plugins.selected_detection / "
            "plugins.selected_correspondence (docs/developer_guide/custom_tracking_plugins.md)")
    return OLD_SEQUENCE_NAMES[name]


def migrate_sequence_selection(parameters: dict) -> None:
    """Translate, in place, the old ``plugins.selected_sequence`` and ``pft_version.Existing_Target``
    into ``plugins.selected_detection`` / ``selected_correspondence``, so the next save writes only
    the new keys. A name that cannot be translated stays, and a run refuses it."""
    plugins = parameters.get("plugins") if isinstance(parameters.get("plugins"), dict) else {}
    pft = parameters.get("pft_version") if isinstance(parameters.get("pft_version"), dict) else {}
    old = plugins.get("selected_sequence")
    existing = bool(pft.get("Existing_Target"))
    if old is None and not existing:
        pft.pop("Existing_Target", None)
        return
    chosen = plugins.get("selected_detection")
    if chosen is None:
        try:
            chosen = detection_for_old_sequence(old or "default", parameters)
        except ValueError:
            return
        chosen = "existing" if existing else chosen
    plugins.pop("selected_sequence", None)
    plugins.pop("available_sequence", None)
    plugins["selected_detection"] = chosen
    plugins.setdefault("selected_correspondence", "default")
    parameters["plugins"] = plugins
    pft.pop("Existing_Target", None)


def stage_selection(parameters: Mapping[str, Any]) -> tuple[str, str]:
    """The (detection, correspondence) methods the parameters select; ValueError if they still name
    an old sequence plugin that has no translation."""
    if not isinstance(parameters, Mapping):
        parameters = {}
    copy = {k: dict(v) if isinstance(v, dict) else v for k, v in parameters.items()}
    migrate_sequence_selection(copy)
    plugins = copy.get("plugins") if isinstance(copy.get("plugins"), dict) else {}
    if plugins.get("selected_sequence") is not None:
        detection_for_old_sequence(plugins["selected_sequence"], copy)
    return (plugins.get("selected_detection") or "default",
            plugins.get("selected_correspondence") or "default")


def splitter_warning(parameters: Mapping[str, Any]) -> str:
    """A note when the run and the calibration disagree about splitting the image, else "".

    Not an error: calibration images may already be cut into one file per view."""
    run = bool((parameters.get("ptv") or {}).get("splitter"))
    cal = bool((parameters.get("cal_ori") or {}).get("cal_splitter"))
    if run == cal:
        return ""
    if run:
        return ("Main parameters split the images into 4 views (ptv.splitter) but the calibration image is not "
                "split (cal_ori.cal_splitter). Right only if each view has its own calibration image file.")
    return ("The calibration image is split into 4 views (cal_ori.cal_splitter) but Main parameters do not "
            "split the images (ptv.splitter). Right only if the recordings are already one file per view.")


def sortgrid_radius(parameters: Mapping[str, Any]) -> int:
    """The calibration's sortgrid radius [px]: ``sortgrid.radius`` of the YAML, the default if
    it is missing or 0."""
    value = (parameters.get("sortgrid") or {}).get("radius")
    return int(value) if value and int(value) > 0 else DEFAULT_SORTGRID_RADIUS
