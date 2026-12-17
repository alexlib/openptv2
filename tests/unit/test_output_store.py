"""The YAML names its output store (``output.store``).

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decisions 1-3 and 7: the path
is relative to the YAML's folder (absolute allowed, must end in ``.zarr``); a
YAML without the key behaves as before; a folder whose YAMLs name different
stores is ambiguous and says so; saving a YAML writes the key.
"""

import os

import pytest
import yaml

from openptv2.storage import RunStore, find_existing_store
from openptv2.storage.run_store import AmbiguousStoreError

pytestmark = pytest.mark.ci


def _yaml(folder, name="parameters_Run1.yaml", store=None, **extra):
    data = {"num_cams": 4, "sequence": {"first": 1, "last": 2}, **extra}
    if store is not None:
        data["output"] = {"store": store}
    path = folder / name
    path.write_text(yaml.safe_dump(data))
    return path


def test_a_yaml_names_its_store_relative_to_its_folder(tmp_path, monkeypatch):
    exp = tmp_path / "exp"
    exp.mkdir()
    y = _yaml(exp, store="res/run_b.zarr")
    monkeypatch.chdir(tmp_path)  # not the YAML's folder
    store = RunStore.open(y)
    assert store.store_path == exp / "res" / "run_b.zarr"
    assert find_existing_store(y) == exp / "res" / "run_b.zarr"
    assert not (exp / "res" / "run.zarr").exists()


def test_an_absolute_store_path_is_used_as_it_is(tmp_path):
    target = tmp_path / "scratch" / "fast.zarr"
    y = _yaml(tmp_path, store=str(target))
    assert RunStore.open(y).store_path == target


def test_a_store_name_must_end_in_zarr(tmp_path):
    y = _yaml(tmp_path, store="res/results")
    with pytest.raises(ValueError, match=r"output\.store.*\.zarr"):
        RunStore.open(y)


def test_a_yaml_without_the_key_behaves_as_before(tmp_path):
    y = _yaml(tmp_path)
    assert RunStore.open(y).store_path == tmp_path / "res" / "run.zarr"
    # a dataset's own store beside the YAML is still found, as before
    other = tmp_path / "ds"
    other.mkdir()
    y2 = _yaml(other)
    RunStore(other / "run.zarr", mode="w").write_correspondences(1, [[0, 0, 0]], [[0, 0, 0, 0]])
    assert find_existing_store(y2) == other / "run.zarr"


def test_a_folder_with_yamls_naming_one_store(tmp_path):
    _yaml(tmp_path, "parameters_Run1.yaml", store="res/shared.zarr")
    _yaml(tmp_path, "parameters_Run2.yaml", store="res/shared.zarr")
    assert RunStore.open(tmp_path).store_path == tmp_path / "res" / "shared.zarr"


def test_a_folder_with_yamls_naming_different_stores_is_ambiguous(tmp_path):
    _yaml(tmp_path, "parameters_Run1.yaml", store="res/a.zarr")
    _yaml(tmp_path, "parameters_Run2.yaml", store="res/b.zarr")
    with pytest.raises(AmbiguousStoreError) as err:
        RunStore.open(tmp_path)
    msg = str(err.value)
    assert "parameters_Run1.yaml" in msg and "a.zarr" in msg
    assert "parameters_Run2.yaml" in msg and "b.zarr" in msg
    with pytest.raises(AmbiguousStoreError):
        find_existing_store(tmp_path)


def test_a_folder_without_the_key_behaves_as_before(tmp_path):
    _yaml(tmp_path, "parameters_Run1.yaml")
    _yaml(tmp_path, "parameters_Run2.yaml")
    assert RunStore.open(tmp_path).store_path == tmp_path / "res" / "run.zarr"


def test_saving_a_yaml_writes_the_key(tmp_path):
    from openptv2.config.parameter_manager import ParameterManager

    src = _yaml(tmp_path, "parameters_Run1.yaml")
    pm = ParameterManager()
    pm.from_yaml(src)
    pm.to_yaml(src)
    assert yaml.safe_load(src.read_text())["output"] == {"store": "res/run.zarr"}

    # a value that is there is kept
    named = _yaml(tmp_path, "parameters_Run2.yaml", store="res/b.zarr")
    pm = ParameterManager()
    pm.from_yaml(named)
    pm.to_yaml(named)
    assert yaml.safe_load(named.read_text())["output"] == {"store": "res/b.zarr"}


def test_the_run_engine_uses_the_active_yaml_in_an_ambiguous_folder(tmp_path):
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline.ptv import _open_run_store

    _yaml(tmp_path, "parameters_Run1.yaml", store="res/a.zarr")
    y2 = _yaml(tmp_path, "parameters_Run2.yaml", store="res/b.zarr")

    class _Exp:
        exp_path = str(tmp_path)

    exp = _Exp()
    exp.pm = ParameterManager()
    exp.pm.from_yaml(y2)
    assert _open_run_store(exp).store_path == tmp_path / "res" / "b.zarr"


def test_a_batch_run_writes_to_the_named_store(tmp_path):
    """A real run: sequence and tracking land in the YAML's store, no other."""
    import contextlib
    import io
    import shutil
    import warnings
    from pathlib import Path

    from openptv2.batch.pyptv_batch import run_batch

    src = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"
    if not src.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(src / part, work / part)
    data = yaml.safe_load((src / "parameters_Run1.yaml").read_text())
    data["output"] = {"store": "res/run_b.zarr"}
    y = work / "parameters_Run1.yaml"
    y.write_text(yaml.safe_dump(data, sort_keys=False))

    cwd = os.getcwd()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            run_batch(y, 10000, 10002, mode="both")
    finally:
        os.chdir(cwd)
    assert not (work / "res" / "run.zarr").exists()
    store = RunStore(work / "res" / "run_b.zarr", mode="r")
    assert store.has_correspondences(10001) and store.has_linkage(10001, "ptv_is")
    assert [r["stage"] for r in store.read_plugin_runs()] == ["detection", "correspondence", "tracking"]


def test_the_parameter_model_checks_the_store_name():
    from pydantic import ValidationError

    from openptv2.config.parameter_models import OutputParams

    assert OutputParams(store="res/b.zarr").store == "res/b.zarr"
    with pytest.raises(ValidationError, match=r"\.zarr"):
        OutputParams(store="res/b")
