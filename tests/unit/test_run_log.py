"""The run log: every run, in ``<experiment folder>/run_log.jsonl``.

docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decisions 8-10: two lines per
run with one run id ("started" before anything runs, "finished" or "failed"
after); the YAML and its SHA-256; the store, frames, steps, plugins, versions;
the SHA-256 of the input files the YAML names (images: pattern and count);
the store's own run record carries the same run id and input hashes.
"""

import contextlib
import hashlib
import io
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from openptv2.pipeline.run_log import (
    LOG_NAME,
    current_run,
    input_files,
    joined_run,
    logged_run,
    read_run_log,
)

pytestmark = pytest.mark.ci

CAVITY = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity_small"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _experiment(folder: Path, **extra) -> Path:
    (folder / "cal").mkdir(parents=True)
    (folder / "img").mkdir()
    for i in (1, 2):
        (folder / "cal" / f"cam{i}.tif.ori").write_text(f"ori {i}\n")
        (folder / "cal" / f"cam{i}.tif.addpar").write_text(f"addpar {i}\n")
    for frame in (100, 101, 102):
        (folder / "img" / f"cam1.{frame}").write_bytes(b"x")
    (folder / "img" / "cam2.100.tif").write_bytes(b"x")
    data = {
        "num_cams": 2,
        "ptv": {"img_cal": ["cal/cam1.tif", "cal/cam2.tif"]},
        "sequence": {"base_name": ["img/cam1.%d", "img/cam2.%d"], "first": 100, "last": 102},
        **extra,
    }
    y = folder / "parameters_Run1.yaml"
    y.write_text(yaml.safe_dump(data))
    return y


def test_a_run_writes_started_then_finished(tmp_path):
    y = _experiment(tmp_path)
    with logged_run(y, source="batch", steps=["sequence"], frames=(100, 102), plugins={"sequence": "default"},
                    store=tmp_path / "res" / "run.zarr", command=["openptv2-batch", "x"]) as run:
        assert current_run() is run
        assert [ln["event"] for ln in read_run_log(tmp_path)] == ["started"]  # before the body ran
    assert current_run() is None
    started, finished = read_run_log(tmp_path)
    assert started["run_id"] == finished["run_id"] == run.run_id
    assert finished["event"] == "finished" and finished["duration_s"] >= 0
    assert started["schema"] == 1 and started["source"] == "batch"
    assert started["command"] == ["openptv2-batch", "x"]
    assert started["yaml"] == "parameters_Run1.yaml"
    assert started["yaml_sha256"] == finished["yaml_sha256"] == _sha(y)
    assert started["store"] == "res/run.zarr"
    assert started["frames"] == [100, 102] and started["steps"] == ["sequence"]
    assert started["plugins"] == {"sequence": "default"}
    assert set(started["versions"]) >= {"openptv2", "python", "numpy"}


def test_the_input_files_are_hashed(tmp_path):
    y = _experiment(tmp_path)
    with logged_run(y, source="batch", steps=["sequence"], frames=(100, 102)):
        pass
    inputs = read_run_log(tmp_path)[0]["inputs"]
    assert inputs["calibration"] == {
        f"cal/cam{i}.tif.{ext}": _sha(tmp_path / "cal" / f"cam{i}.tif.{ext}")
        for i in (1, 2) for ext in ("ori", "addpar")
    }
    # images: the pattern and how many of the run's frames exist, never hashed
    assert inputs["images"] == [{"pattern": "img/cam1.%d", "count": 3}, {"pattern": "img/cam2.%d", "count": 1}]
    assert inputs["masks"] == {} and inputs["roi_masks"] == {}


def test_masks_and_roi_polygons_are_hashed_and_a_missing_file_is_none(tmp_path):
    y = _experiment(tmp_path, masking={"mask_flag": True, "mask_base_name": "masks/bg%d.tif"})
    (tmp_path / "masks").mkdir()
    (tmp_path / "masks" / "bg1.tif").write_bytes(b"bg")
    (tmp_path / "mask_0.txt").write_text("0 0\n10 0\n10 10\n")
    params = yaml.safe_load(y.read_text())
    inputs = input_files(params, tmp_path, (100, 102))
    assert inputs["masks"] == {"masks/bg1.tif": _sha(tmp_path / "masks" / "bg1.tif"), "masks/bg2.tif": None}
    assert inputs["roi_masks"] == {"mask_0.txt": _sha(tmp_path / "mask_0.txt")}
    # a changed calibration file changes its hash
    before = inputs["calibration"]["cal/cam1.tif.ori"]
    (tmp_path / "cal" / "cam1.tif.ori").write_text("moved camera\n")
    assert input_files(params, tmp_path, (100, 102))["calibration"]["cal/cam1.tif.ori"] != before


def test_a_failed_run_is_logged_with_its_error_and_still_raises(tmp_path):
    y = _experiment(tmp_path)
    with pytest.raises(ZeroDivisionError):
        with logged_run(y, source="gui", steps=["tracking"]):
            1 / 0
    started, failed = read_run_log(tmp_path)
    assert failed["event"] == "failed" and failed["run_id"] == started["run_id"]
    assert failed["error"].startswith("ZeroDivisionError")


def test_runs_nest_into_one(tmp_path):
    y = _experiment(tmp_path)
    with logged_run(y, source="batch", steps=["sequence", "tracking"]) as outer:
        with logged_run(y, source="library", steps=["sequence"]) as inner:
            assert inner is outer
    assert [ln["event"] for ln in read_run_log(tmp_path)] == ["started", "finished"]


def test_a_worker_joins_the_parents_run(tmp_path):
    y = _experiment(tmp_path)
    with logged_run(y, source="batch", steps=["sequence"]) as parent:
        pass
    with joined_run(parent) as joined:  # as in a spawned worker
        with logged_run(y, source="library", steps=["sequence"]) as stage:
            assert stage is joined is parent
    assert len(read_run_log(tmp_path)) == 2  # the worker wrote nothing


def test_a_run_that_cannot_be_logged_does_not_run(tmp_path):
    y = _experiment(tmp_path)
    (tmp_path / LOG_NAME).mkdir()  # not a writable file
    ran = []
    with pytest.raises(OSError):
        with logged_run(y, source="batch", steps=["sequence"]):
            ran.append(True)
    assert ran == []


def test_a_damaged_line_does_not_hide_the_others(tmp_path):
    y = _experiment(tmp_path)
    with logged_run(y, source="batch", steps=["sequence"]):
        pass
    with (tmp_path / LOG_NAME).open("a") as f:
        f.write("{not json\n")
    with logged_run(y, source="batch", steps=["sequence"]):
        pass
    assert [ln["event"] for ln in read_run_log(tmp_path)] == ["started", "finished"] * 2


def _cavity(tmp_path: Path) -> Path:
    if not CAVITY.exists():
        pytest.skip("test_cavity_small not found")
    work = tmp_path / "cavity"
    for part in ("cal", "img", "parameters"):
        shutil.copytree(CAVITY / part, work / part)
    shutil.copy(CAVITY / "parameters_Run1.yaml", work / "parameters_Run1.yaml")
    return work


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def test_a_batch_run_is_one_logged_run_and_the_store_record_points_at_it(tmp_path):
    from openptv2.batch.pyptv_batch import run_batch
    from openptv2.storage import RunStore

    work = _cavity(tmp_path)
    y = work / "parameters_Run1.yaml"
    _quiet(run_batch, y, 10000, 10002, mode="both")

    log = read_run_log(work)
    assert [ln["event"] for ln in log] == ["started", "finished"]
    started, finished = log
    assert started["source"] == "batch" and started["steps"] == ["detection", "correspondence", "tracking"]
    assert started["frames"] == [10000, 10002] and started["yaml_sha256"] == _sha(y)
    assert started["execution"]["mode"] == "both"
    assert [s["stage"] for s in finished["stages"]] == ["detection", "correspondence", "tracking"]
    assert all(v is not None for v in started["inputs"]["calibration"].values())
    assert {im["count"] for im in started["inputs"]["images"]} == {3}

    records = RunStore(work / "res" / "run.zarr", mode="r").read_plugin_runs()
    assert [r["run_id"] for r in records] == [started["run_id"]] * 3
    assert records[0]["inputs"] == started["inputs"]


def test_a_failing_batch_run_is_logged_as_failed(tmp_path):
    from openptv2.batch.pyptv_batch import ProcessingError, run_batch

    work = _cavity(tmp_path)
    (work / "plugins").mkdir()
    (work / "plugins" / "boom.py").write_text(
        "class Detection:\n"
        "    def __init__(self, ptv=None, exp=None):\n"
        "        pass\n"
        "    def do_detection(self):\n"
        "        raise RuntimeError('camera 3 is dark')\n"
    )
    with pytest.raises(ProcessingError):
        _quiet(run_batch, work / "parameters_Run1.yaml", 10000, 10001, mode="detect", detection_plugin="boom")
    started, failed = read_run_log(work)
    assert started["plugins"]["detection"] == "boom"
    assert failed["event"] == "failed" and "camera 3 is dark" in failed["error"]


def test_a_parallel_batch_run_is_one_logged_run(tmp_path):
    from openptv2.batch.pyptv_batch_parallel import main

    work = _cavity(tmp_path)
    _quiet(main, work / "parameters_Run1.yaml", 10000, 10003, n_processes=2, mode="both")
    log = read_run_log(work)
    assert [ln["event"] for ln in log] == ["started", "finished"]
    assert log[0]["execution"]["processes"] == 2


def test_a_gui_action_is_logged_as_gui(tmp_path, monkeypatch):
    """The GUI's entry points (toolkit-free, in openptv2.pipeline.ptv)."""
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline import ptv

    y = _experiment(tmp_path)
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "noop.py").write_text(
        "class Detection:\n"
        "    def __init__(self, ptv=None, exp=None):\n"
        "        pass\n"
        "    def do_detection(self):\n"
        "        pass\n"
        "class Correspondence:\n"
        "    reads = ()\n"
        "    def __init__(self, ptv=None, exp=None):\n"
        "        pass\n"
        "    def do_correspondence(self):\n"
        "        pass\n"
    )
    monkeypatch.chdir(tmp_path)
    pm = ParameterManager()
    pm.from_yaml(y)
    pm.parameters.setdefault("plugins", {})["selected_detection"] = "noop"  # as the Sequence tab saves it
    pm.parameters["plugins"]["selected_correspondence"] = "noop"
    exp = SimpleNamespace(pm=pm, exp_path=str(tmp_path))
    _quiet(ptv.run_sequence_plugin, exp)
    started, finished = read_run_log(tmp_path)
    assert started["source"] == "gui" and started["plugins"] == {"detection": "noop", "correspondence": "noop"}
    assert [s["stage"] for s in finished["stages"] if s["stage"] != "clear_stale"] == ["detection", "correspondence"]
    assert finished["stages"][0]["plugin"] == "noop"


def test_a_script_run_through_the_loader_is_logged(tmp_path, monkeypatch):
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.plugins import run_stage_plugin

    y = _experiment(tmp_path)
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "noop.py").write_text(
        "class Detection:\n    def __init__(self, ptv=None, exp=None):\n        pass\n"
        "    def do_detection(self):\n        pass\n"
    )
    monkeypatch.chdir(tmp_path)
    pm = ParameterManager()
    pm.from_yaml(y)
    _quiet(run_stage_plugin, "detection", "noop", SimpleNamespace(pm=pm, exp_path=str(tmp_path)))
    assert [(ln["event"], ln.get("source")) for ln in read_run_log(tmp_path)] == [
        ("started", "library"), ("finished", None)
    ]


def test_an_unknown_plugin_is_not_a_run(tmp_path, monkeypatch):
    """Resolving the plugin comes first: a name that resolves to nothing runs nothing."""
    from openptv2.config.parameter_manager import ParameterManager
    from openptv2.pipeline import ptv
    from openptv2.plugins import PluginError

    y = _experiment(tmp_path)
    monkeypatch.chdir(tmp_path)
    pm = ParameterManager()
    pm.from_yaml(y)
    pm.parameters.setdefault("plugins", {})["selected_detection"] = "nope"  # as the Sequence tab saves it
    exp = SimpleNamespace(pm=pm, exp_path=str(tmp_path))
    with pytest.raises(PluginError):
        ptv.run_sequence_plugin(exp)
    assert read_run_log(tmp_path) == []


def test_a_run_that_follows_no_yaml_file_is_not_logged(tmp_path, monkeypatch):
    """A script's in-memory experiment: nothing to tie the run to, and no log
    file dropped into whatever folder the script runs from."""
    from openptv2.plugins import run_stage_plugin

    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "noop.py").write_text(
        "class Detection:\n    def __init__(self, ptv=None, exp=None):\n        pass\n"
        "    def do_detection(self):\n        pass\n"
    )
    monkeypatch.chdir(tmp_path)
    _quiet(run_stage_plugin, "detection", "noop", SimpleNamespace(exp_path=str(tmp_path)))
    assert not (tmp_path / LOG_NAME).exists()
