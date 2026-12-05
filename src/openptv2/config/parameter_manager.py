from pathlib import Path

import yaml

from openptv2.plugins import discover_available_plugins as scan_plugins_dir

from . import legacy_parameters as legacy_params
from .parameter_models import AllParams


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ParameterManager:
    # .par files whose legacy-params class needs n_img (and nr, for man_ori).
    _N_IMG_PAR_FILES = frozenset(
        {
            "cal_ori.par",
            "sequence.par",
            "targ_rec.par",
            "man_ori.par",
            "multi_planes.par",
            "sortgrid.par",
        }
    )

    def _instantiate(self, cls, filename, dir_path):
        """Build a legacy-params object, passing n_img/nr when the class requires it."""
        if filename not in self._N_IMG_PAR_FILES:
            return cls(path=dir_path)
        if filename == "man_ori.par":
            return cls(n_img=self.num_cams, nr=[], path=dir_path)
        return cls(n_img=self.num_cams, path=dir_path)

    @staticmethod
    def _pad_list_to_length(values: list, length: int) -> list:
        """Repeat the last element to reach `length`, then truncate to it."""
        if len(values) >= length:
            return values[:length]
        last = values[-1] if values else ""
        return values + [last for _ in range(length - len(values))]

    def get_target_filenames(self):
        """Return the list of target_filenames for the current experiment, based on YAML parameters and splitter mode."""
        seq_params = self.parameters.get("sequence")
        ptv_params = self.parameters.get("ptv")
        base_names = seq_params.get("base_name")
        num_cams = self.num_cams
        # Splitter mode: one base_name, output cam1, cam2, ... in same folder
        if ptv_params.get("splitter", False):
            if not base_names:
                return []
            img_path = Path(base_names[0]).parent
            return [img_path / f"cam{i + 1}" for i in range(num_cams)]
        # Non-splitter: one base_name per camera
        else:
            return [Path(bn).parent / f"cam{i + 1}" for i, bn in enumerate(base_names)]

    def __init__(self):
        self.parameters = {}
        self.num_cams = 0
        self._class_map = self._get_class_map()
        self.plugins_info = {}  # Initialize plugins_info
        # SHA-256 of the YAML file as loaded or last saved by this manager: the
        # file changed on disk when it no longer matches (changed_on_disk)
        self.loaded_sha256 = None

    def _get_class_map(self):
        dummy_path = Path(".")
        class_map = {}
        # Map .par filenames to legacy parameter classes
        for cls in [
            legacy_params.PtvParams,
            legacy_params.CriteriaParams,
            legacy_params.DetectPlateParams,
            legacy_params.OrientParams,
            legacy_params.TrackingParams,
            legacy_params.PftVersionParams,
            legacy_params.ExamineParams,
            legacy_params.DumbbellParams,
            legacy_params.ShakingParams,
        ]:
            class_map[cls(path=dummy_path).filename] = cls
        for cls in [
            legacy_params.CalOriParams,
            legacy_params.SequenceParams,
            legacy_params.TargRecParams,
            legacy_params.MultiPlaneParams,
            legacy_params.SortGridParams,
        ]:
            class_map[cls(n_img=0, path=dummy_path).filename] = cls
        class_map[
            legacy_params.ManOriParams(n_img=0, nr=[], path=dummy_path).filename
        ] = legacy_params.ManOriParams
        return class_map

    def from_directory(self, dir_path) -> dict:
        """Load parameters from a directory containing .par files."""
        dir_path = Path(dir_path)
        self.parameters = {}
        ptv_par = dir_path / "ptv.par"
        if ptv_par.exists():
            ptv = legacy_params.PtvParams(path=dir_path)
            ptv.read()
            self.num_cams = ptv.n_img
        # print(f"[DEBUG] num_cams after reading ptv.par: {self.num_cams}")
        for par_file in sorted(dir_path.glob("*.par")):
            filename = par_file.name
            if filename in self._class_map:
                cls = self._class_map[filename]
                obj = self._instantiate(cls, filename, dir_path)
                obj.read()
                # Only include attributes that are actual parameters (not class/static fields)
                # Use the class's 'fields' property if available, else filter by excluding known non-parameter fields
                if hasattr(obj, "fields") and isinstance(obj.fields, (list, tuple)):
                    d = {k: getattr(obj, k) for k in obj.fields if hasattr(obj, k)}
                else:
                    d = {
                        k: getattr(obj, k)
                        for k in dir(obj)
                        if not k.startswith("_")
                        and not callable(getattr(obj, k))
                        and k
                        not in [
                            "path",
                            "exp_path",
                            "default_path",
                            "filename",
                            "fields",
                            "n_img",
                        ]
                    }
                self.parameters[par_file.stem] = d

        # # Debug print for tracking parameters after loading from directory
        # if 'track' in self.parameters:
        #     print("[DEBUG] 'track' parameters after from_directory:", self.parameters['track'])
        # else:
        #     print("[DEBUG] 'track' section missing after from_directory!")

        # Debug print for cam_id expectations
        # print(f"[DEBUG] Expected cam_id values after from_directory: {list(range(self.num_cams))}")

        # Read man_ori.dat if present and add to parameters as 'man_ori_coordinates'
        man_ori_dat = dir_path / "man_ori.dat"
        if man_ori_dat.exists():
            coords = {}
            try:
                with man_ori_dat.open("r") as f:
                    lines = [line.strip() for line in f if line.strip()]
                num_cams = self.num_cams
                for cam_idx in range(num_cams):
                    cam_key = f"camera_{cam_idx}"
                    coords[cam_key] = {}
                    for pt_idx in range(4):
                        line_idx = cam_idx * 4 + pt_idx
                        if line_idx < len(lines):
                            x_str, y_str = lines[line_idx].split()
                            coords[cam_key][f"point_{pt_idx + 1}"] = {
                                "x": float(x_str),
                                "y": float(y_str),
                            }
                        else:
                            coords[cam_key][f"point_{pt_idx + 1}"] = {
                                "x": 0.0,
                                "y": 0.0,
                            }
                self.parameters["man_ori_coordinates"] = coords
            except Exception as e:
                print(f"Warning: Failed to read man_ori.dat: {e}")

        # Ensure splitter and cal_splitter are present in ptv and cal_ori after reading
        if "ptv" in self.parameters:
            self.parameters["ptv"]["splitter"] = getattr(self, "splitter", False)
        if "cal_ori" in self.parameters:
            self.parameters["cal_ori"]["cal_splitter"] = getattr(
                self, "cal_splitter", False
            )

        # Fallback: if cal_ori image lists are empty but ptv.img_cal has values, copy them
        # (happens when num_cams was 0 during cal_ori.par conversion)
        cal_ori = self.parameters.get("cal_ori", {})
        ptv = self.parameters.get("ptv", {})
        if not cal_ori.get("img_cal_name") and ptv.get("img_cal"):
            cal_ori["img_cal_name"] = list(ptv["img_cal"])
            cal_ori["img_ori"] = [f"{p}.ori" for p in ptv["img_cal"]]
            print("Info: Populated cal_ori img_cal_name/img_ori from ptv.img_cal")

        # Default masking parameters
        if "masking" not in self.parameters:
            self.parameters["masking"] = {"mask_flag": False, "mask_base_name": ""}
            print("Info: Added default masking parameters")
        # Default unsharp mask parameters
        if "unsharp_mask" not in self.parameters:
            self.parameters["unsharp_mask"] = {
                "flag": False,
                "size": 3,
                "strength": 1.0,
            }
            print("Info: Added default unsharp mask parameters")

        # Plugins — always use scan_plugins_dir (handles missing dir gracefully)
        self.parameters["plugins"] = scan_plugins_dir(dir_path.parent / "plugins")

        self._validate_warn(dir_path)

    def to_yaml(self, file_path) -> dict:
        """Write parameters to a YAML file."""
        file_path = Path(file_path)
        out = {"num_cams": self.num_cams}
        # Remove 'default_path' and 'filename' from all parameter dicts (all classes)
        filtered_params = {}
        for k, v in self.parameters.items():
            if isinstance(v, dict):
                filtered_params[k] = {
                    ik: iv
                    for ik, iv in v.items()
                    if ik not in ("default_path", "filename")
                }
            else:
                filtered_params[k] = v

        # Insert splitter under ptv, cal_splitter under cal_ori only if not already present
        if "ptv" in filtered_params and "splitter" not in filtered_params["ptv"]:
            filtered_params["ptv"]["splitter"] = False
        if (
            "cal_ori" in filtered_params
            and "cal_splitter" not in filtered_params["cal_ori"]
        ):
            filtered_params["cal_ori"]["cal_splitter"] = False

        # Add plugins section if available
        if hasattr(self, "plugins_info"):
            out["plugins"] = self.plugins_info
        out.update(filtered_params)

        # Persist only the plugin *selection*. Which plugins are available is
        # a runtime fact (installed package + local plugins/ dir), rediscovered
        # by the GUI and batch runners on every start — persisting the lists
        # produces stale YAML entries.
        if isinstance(out.get("plugins"), dict):
            out["plugins"] = {
                "selected_tracking": out["plugins"].get("selected_tracking", "default"),
                "selected_sequence": out["plugins"].get("selected_sequence", "default"),
            }

        def convert(obj):
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(i) for i in obj]
            elif isinstance(obj, Path):
                return str(obj)
            else:
                return obj

        data = convert(out)

        # The YAML names its output store (docs/plans/2026-12-04-yaml-source-
        # of-truth.md, decision 3): a YAML without the key gets the store it
        # used so far, written explicitly, and memory agrees with the file.
        output = data.get("output") if isinstance(data.get("output"), dict) else {}
        if not output.get("store"):
            from openptv2.storage import default_store_name

            output = {**output, "store": default_store_name(file_path.parent)}
            data["output"] = output
            self.parameters["output"] = dict(output)

        text = yaml.safe_dump(data, default_flow_style=False, sort_keys=False)
        own = self.yaml_path_is(file_path)
        if not (file_path.is_file() and file_path.read_text(encoding="utf-8") == text):
            # saving what the file already says leaves it untouched
            with file_path.open("w", encoding="utf-8") as f:
                f.write(text)
        if own:
            self.loaded_sha256 = _sha256(file_path)

    def yaml_path_is(self, file_path) -> bool:
        """Whether ``file_path`` is the YAML this manager loaded."""
        own = getattr(self, "yaml_path", None)
        return own is not None and Path(file_path).resolve() == Path(own).resolve()

    def changed_on_disk(self) -> bool:
        """Whether the loaded YAML changed on disk since this manager loaded or
        last saved it (a batch run wrote its overrides into it, another tool
        saved it): saving now would silently revert that change
        (docs/plans/2026-12-04-yaml-source-of-truth.md, decision 12)."""
        path = getattr(self, "yaml_path", None)
        if path is None or self.loaded_sha256 is None or not Path(path).is_file():
            return False
        return _sha256(Path(path)) != self.loaded_sha256

    def from_yaml(self, file_path):
        """Load parameters from a YAML file.

        When the file validates against AllParams, the stored dict is the
        model's dump: values coerced to the declared field types (the fix for
        the Int-trait-receives-float class of GUI bug). exclude_unset keeps
        the dump limited to what the YAML actually contains — absent sections
        and keys stay absent (the plugins section in particular must not be
        invented; availability is a runtime fact). Unknown keys survive
        (extra="allow" on all section models). On validation failure the raw
        data is kept and a warning printed — same tolerant behavior as before.
        """
        file_path = Path(file_path)
        with file_path.open("r") as f:
            data = yaml.safe_load(f)

        self.num_cams = data.get("num_cams")
        try:
            model = AllParams.model_validate(data)
            self.parameters = model.model_dump(exclude_unset=True)
            self.num_cams = model.num_cams
        except Exception as exc:
            print(f"Warning: parameter validation failed ({file_path}): {exc}")
            self.parameters = data
        self.yaml_path = Path(file_path).resolve()
        self.exp_path = self.yaml_path.parent
        self.loaded_sha256 = _sha256(self.yaml_path)

        # A dataset with no manual-orientation seed yet (e.g. a fresh
        # calibration with no prior parameters/ directory) has no man_ori
        # section at all -- get_section('man_ori') in the calibration
        # parameter dialog raises KeyError on that, blocking the very
        # "Manual orient." workflow meant to create the seed in the first
        # place. Inject a harmless placeholder (4 dummy IDs per camera) so
        # the dialog opens; clicking through "Manual orient." overwrites it.
        if "man_ori" not in self.parameters and self.num_cams:
            self.parameters["man_ori"] = {"nr": [1, 2, 3, 4] * self.num_cams}
            print("Info: Added default man_ori seed placeholder")

    def to_directory(self, dir_path):
        """Write parameters to a legacy directory as .par files."""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        # Do NOT write splitter or cal_splitter to directory (par) files; they are YAML-only
        for name, data in self.parameters.items():
            filename = f"{name}.par"
            if filename in self._class_map:
                cls = self._class_map[filename]
                obj = self._instantiate(cls, filename, dir_path)
                # cal_ori.par's image lists must match num_cams exactly: pad by
                # repeating the last entry, or truncate.
                if filename == "cal_ori.par":
                    if "img_cal_name" in data and isinstance(
                        data["img_cal_name"], list
                    ):
                        data["img_cal_name"] = self._pad_list_to_length(
                            data["img_cal_name"], self.num_cams
                        )
                    if "img_ori" in data and isinstance(data["img_ori"], list):
                        data["img_ori"] = self._pad_list_to_length(
                            data["img_ori"], self.num_cams
                        )
                for k, v in data.items():
                    if hasattr(obj, k):
                        setattr(obj, k, v)
                if hasattr(obj, "n_img"):
                    obj.n_img = self.num_cams
                obj.write()

        # Write man_ori.dat if 'man_ori_coordinates' is present in parameters
        coords = self.parameters.get("man_ori_coordinates")
        if coords:
            man_ori_dat = dir_path / "man_ori.dat"
            try:
                with man_ori_dat.open("w") as f:
                    num_cams = self.num_cams
                    for cam_idx in range(num_cams):
                        cam_key = f"camera_{cam_idx}"
                        for pt_idx in range(4):
                            pt_key = f"point_{pt_idx + 1}"
                            pt = coords.get(cam_key, {}).get(
                                pt_key, {"x": 0.0, "y": 0.0}
                            )
                            f.write(f"{pt['x']} {pt['y']}\n")
            except Exception as e:
                print(f"Warning: Failed to write man_ori.dat: {e}")

    def _validate_warn(self, source=None):
        try:
            self.validated()
        except Exception as exc:
            print(f"Warning: parameter validation failed ({source}): {exc}")

    def validated(self) -> AllParams:
        """Return a fully-validated AllParams model from current parameters dict."""
        data = {"num_cams": self.num_cams, **self.parameters}
        return AllParams.model_validate(data)

    def get_n_cam(self):
        return self.num_cams

    def get_parameter(self, name):
        """Get a specific parameter by name, returning None if not found."""
        parameter = self.parameters.get(name, None)
        if parameter is None:
            raise ValueError(f"{name} returns None")
        return parameter

    def get_section(self, section: str) -> dict:
        """Return the named parameter section dict; raise KeyError if missing."""
        if section not in self.parameters:
            raise KeyError(
                f"Parameter section '{section}' not found. Available: {list(self.parameters)}"
            )
        return self.parameters[section]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert between .par directory and YAML file."
    )
    parser.add_argument("source", type=Path, help="Source directory or YAML file.")
    parser.add_argument(
        "destination", type=Path, help="Destination YAML file or directory."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--to-yaml", action="store_true", help="Convert directory to YAML."
    )
    group.add_argument(
        "--to-dir", action="store_true", help="Convert YAML to directory."
    )
    args = parser.parse_args()
    pm = ParameterManager()
    if args.to_yaml:
        pm.from_directory(args.source)
        pm.to_yaml(args.destination)
    elif args.to_dir:
        pm.from_yaml(args.source)
        pm.to_directory(args.destination)
