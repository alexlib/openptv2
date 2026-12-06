import importlib
import sys
from pathlib import Path

import pytest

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
    import openptv2.gui.pyptv as _pyptv_base

    import openptv2
    import openptv2.gui as _gui

    sys.modules["pyptv"] = _pyptv_base

    for sub, target in _gui.submodule_mapping.items():
        try:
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

from tests._support import find_test_data_root

TEST_DATA_ROOT = find_test_data_root(Path(__file__))


# Run outputs and litter that a session copy leaves behind.
_RUN_OUTPUTS = ("res", "run.zarr", "run_log.jsonl", "tmp*.txt")


def _session_copy(tmp_path_factory, name: str) -> Path:
    """A writable copy of a checked-in dataset, shared by the session: a batch
    run writes its command-line values into the YAML (docs/plans/
    2026-12-04-yaml-source-of-truth.md, decision 6), which must never touch
    the committed files."""
    import shutil

    src = TEST_DATA_ROOT / name
    if not src.exists():
        pytest.skip(f"Test data directory {src} not found")
    dst = tmp_path_factory.mktemp("data") / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*_RUN_OUTPUTS))
    return dst


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory):
    """The cavity dataset (a session-wide writable copy)."""
    return _session_copy(tmp_path_factory, "test_cavity")


@pytest.fixture(scope="session")
def test_cavity_integration_dir(test_data_dir):
    """Backward-compatible alias to the canonical cavity test dataset."""
    return test_data_dir


@pytest.fixture
def cavity_workdir(test_data_dir, tmp_path):
    """Per-test writable copy of the cavity dataset under tmp_path.

    Tests that emit YAML/txt/res artifacts must run against this instead of
    the session ``test_data_dir`` so they never litter the checked-in
    test_data/test_cavity. pytest removes tmp_path automatically."""
    import shutil

    dst = tmp_path / "test_cavity"
    # Skip prior-run outputs so the copy is clean and cheap-ish.
    shutil.copytree(
        test_data_dir,
        dst,
        ignore=shutil.ignore_patterns("tmp*.yaml", "tmp*.txt", "res"),
    )
    return dst


@pytest.fixture(scope="session")
def small_dir(tmp_path_factory):
    """The test_cavity_small dataset (a session-wide writable copy)."""
    return _session_copy(tmp_path_factory, "test_cavity_small")


@pytest.fixture(scope="session")
def small_yaml(small_dir):
    y = small_dir / "parameters_Run1.yaml"
    if not y.exists():
        pytest.skip(f"parameters_Run1.yaml not found in {small_dir}")
    return y


# ── test_rembg_small fixtures ────────────────────────────────────────────────


@pytest.fixture(scope="session")
def rembg_small_dir():
    """Path to the test_rembg_small dataset."""
    d = TEST_DATA_ROOT / "test_rembg_small"
    if not d.exists():
        pytest.skip(f"test_rembg_small not found at {d}")
    return d


@pytest.fixture(scope="session")
def rembg_small_yaml(rembg_small_dir):
    y = rembg_small_dir / "parameters_Run1.yaml"
    if not y.exists():
        pytest.skip(f"parameters_Run1.yaml not found in {rembg_small_dir}")
    return y
