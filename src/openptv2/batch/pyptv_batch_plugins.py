"""PyPTV_BATCH: Batch processing script with plugin support

Script for PyPTV experiments that have been set up using the GUI.
Supports custom detection, correspondence and tracking plugins.

Example:
    python pyptv_batch_plugins.py tests/test_splitter 10000 10004 --tracking splitter --sequence splitter
"""

import importlib
import json
import sys
from pathlib import Path
from typing import Any

# Register optv package and its submodules as aliases in sys.modules for legacy compatibility
try:
    import openptv2

    sys.modules["optv"] = openptv2
    for sub in [
        "correspondences",
        "tracker",
        "orientation",
        "calibration",
        "parameters",
        "imgcoord",
    ]:
        try:
            mod = importlib.import_module(f"openptv2.{sub}")
            sys.modules[f"optv.{sub}"] = mod
        except ImportError:
            pass
except ImportError:
    pass

# Register pyptv package and its submodules as aliases in sys.modules
try:
    import openptv2.gui as _gui
    import openptv2.gui.pyptv as _pyptv_base

    sys.modules["pyptv"] = _pyptv_base

    for sub, target in _gui.submodule_mapping.items():
        try:
            # Map the alias directly using the registered lazy shim
            shim = sys.modules[f"openptv2.gui.pyptv.{sub}"]
            sys.modules[f"pyptv.{sub}"] = shim
        except KeyError:
            try:
                mod = importlib.import_module(target)
                sys.modules[f"pyptv.{sub}"] = mod
                sys.modules[f"openptv2.gui.pyptv.{sub}"] = mod
            except ImportError:
                pass
except ImportError:
    pass

from openptv2.config.experiment import Experiment


def load_plugins_config(exp_path: Path) -> Any:
    """Load available plugins from experiment parameters (YAML) with fallback to plugins.json"""
    try:
        experiment = Experiment()
        pm = experiment.pm
        if pm is None:
            raise RuntimeError("Experiment parameter manager is unavailable")
        pm.from_yaml(exp_path)  # Corrected to use exp_path
        plugins_params = pm.parameters.get("plugins", None)
        if plugins_params is not None:
            return {
                **{stage: plugins_params.get(f"available_{stage}", ["default"])
                   for stage in ("detection", "correspondence", "tracking")},
                **{f"selected_{stage}": plugins_params.get(f"selected_{stage}", "default")
                   for stage in ("detection", "correspondence", "tracking")},
            }
    except Exception as e:
        print(f"Error loading plugins from YAML: {e}")
    # Fallback to plugins.json for backward compatibility (deprecated)
    plugins_file = exp_path.parent / "plugins.json"  # Corrected to use exp_path
    if plugins_file.exists():
        print(
            "WARNING: Using deprecated plugins.json - please migrate to YAML parameters"
        )
        with open(plugins_file, "r") as f:
            return json.load(f)
    return {"tracking": ["default"], "detection": ["default"], "correspondence": ["default"]}


def run_batch(
    yaml_file: Path,
    seq_first: int,
    seq_last: int,
    tracking_plugin: str | None = None,
    sequence_plugin: str | None = None,
    mode: str = "both",
) -> None:
    """Deprecated: use openptv2.batch.pyptv_batch.run_batch instead.

    Kept for backward compatibility with direct callers/tests using this
    module's legacy signature and keyword order (tracking_plugin before
    sequence_plugin).
    """
    from openptv2.batch.pyptv_batch import run_batch as _run_batch

    _run_batch(
        Path(yaml_file),
        seq_first,
        seq_last,
        mode=mode,
        sequence_plugin=sequence_plugin,
        tracking_plugin=tracking_plugin,
    )


def main():
    """Main entry point with argparse and --mode support"""
    import argparse

    parser = argparse.ArgumentParser(
        description="PyPTV batch processing with plugins. Supports running only sequence, only tracking, or both."
    )
    parser.add_argument("yaml_file", type=str, help="Path to YAML parameter file.")
    parser.add_argument("first_frame", type=int, help="First frame number.")
    parser.add_argument("last_frame", type=int, help="Last frame number.")
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["both", "sequence", "detect", "match", "tracking"],
        help="Which steps to run: both (default), sequence, or tracking.",
    )
    parser.add_argument("--sequence", type=str, help="Old combined sequence name (its detection method).")
    parser.add_argument("--tracking", type=str, help="Tracking plugin to use.")
    args = parser.parse_args()
    yaml_file = Path(args.yaml_file).resolve()
    first_frame = args.first_frame
    last_frame = args.last_frame
    mode = args.mode
    # Show available plugins
    config = load_plugins_config(yaml_file)
    for stage in ("detection", "correspondence", "tracking"):
        print(f"Available {stage} plugins: {config.get(stage, ['default'])}")
    # names not given come from the selection saved in the YAML
    run_batch(yaml_file, first_frame, last_frame, args.tracking, args.sequence, mode)


if __name__ == "__main__":
    main()
