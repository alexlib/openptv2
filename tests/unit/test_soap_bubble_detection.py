"""The soap_bubble detection plugin: glints closer than the group radius become one bubble."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from openptv2.algorithms.tracking_frame_buf import Target, TargetArray
from openptv2.plugins.loader import BUILTIN_DETECTION_PLUGINS, resolve_plugin_module
from openptv2.plugins.soap_bubble_detection import (
    SoapBubbleParams,
    bubble_centres,
    group_glints,
    group_targets,
)


def _targets(rows):
    out = TargetArray(len(rows))
    for i, (x, y, n, sumg) in enumerate(rows):
        out[i] = Target(pnr=i, x=x, y=y, n=n, nx=2, ny=2, sumg=sumg, tnr=-1)
    return out


def test_group_glints_joins_close_glints_and_chains():
    x = np.array([10.0, 13.0, 16.0, 50.0, 80.0])
    y = np.array([10.0, 10.0, 10.0, 50.0, 80.0])
    labels = group_glints(x, y, radius=5.0)
    # 10-13-16 is a chain within 5 px, the other two stand alone
    assert labels[0] == labels[1] == labels[2]
    assert len({labels[0], labels[3], labels[4]}) == 3
    assert list(group_glints(x, y, radius=0)) == [0, 1, 2, 3, 4]
    assert len(group_glints(np.zeros(0), np.zeros(0), 5.0)) == 0


def test_centres_of_a_two_glint_bubble():
    x, y = np.array([10.0, 14.0]), np.array([20.0, 20.0])
    sumg, labels = np.array([30, 10]), np.array([0, 0])
    assert bubble_centres(x, y, sumg, labels, "midpoint") == (pytest.approx([12.0]), pytest.approx([20.0]))
    assert bubble_centres(x, y, sumg, labels, "weighted") == (pytest.approx([11.0]), pytest.approx([20.0]))
    assert bubble_centres(x, y, sumg, labels, "brightest") == (pytest.approx([10.0]), pytest.approx([20.0]))
    assert bubble_centres(x, y, sumg, labels, "box") == (pytest.approx([12.0]), pytest.approx([20.0]))
    with pytest.raises(ValueError, match="unknown centre"):
        bubble_centres(x, y, sumg, labels, "middle")


def test_brightest_picks_per_group():
    x = np.array([0.0, 3.0, 40.0, 43.0, 46.0])
    y = np.zeros(5)
    sumg = np.array([5, 9, 7, 2, 8])
    labels = group_glints(x, y, 5.0)
    cx, _ = bubble_centres(x, y, sumg, labels, "brightest")
    assert sorted(cx) == [3.0, 46.0]


def test_group_targets_adds_pixels_and_grey():
    targs = _targets([(10.0, 10.0, 3, 20), (13.0, 10.0, 2, 12), (60.0, 60.0, 4, 30)])
    out = list(group_targets(targs, 5.0, "midpoint"))
    assert len(out) == 2
    pair = min(out, key=lambda t: t.x)
    assert (pair.x, pair.y, pair.n, pair.sumg) == (pytest.approx(11.5), pytest.approx(10.0), 5, 32)
    assert len(list(group_targets(targs, 0, "midpoint"))) == 3


def test_params_defaults():
    p = SoapBubbleParams()
    assert p.group_radius == 5.0 and p.centre == "midpoint"
    with pytest.raises(Exception):
        SoapBubbleParams(centre="middle")


def test_soap_bubble_is_registered():
    mod = resolve_plugin_module("soap_bubble", BUILTIN_DETECTION_PLUGINS)
    assert mod.Detection.params_section == "soap_bubble"


def test_soap_bubble_batch_end_to_end(tmp_path):
    """Selected in the YAML, the plugin runs through the batch pipeline: never more targets than the
    standard detector, and the matching still finds 3D points."""
    from openptv2.batch.pyptv_batch import run_batch
    from openptv2.storage import RunStore

    src = Path(__file__).parents[2] / "test_data" / "test_cavity_small"
    counts = {}
    for name, extra in (("default", {}), ("soap_bubble", {"soap_bubble": {"group_radius": 6.0}})):
        work = tmp_path / name
        shutil.copytree(src, work)
        yml = work / "parameters_Run1_1.yaml"
        params = yaml.safe_load(yml.read_text())
        params.setdefault("plugins", {})["selected_detection"] = name
        params.update(extra)
        yml.write_text(yaml.safe_dump(params, sort_keys=False))
        run_batch(yaml_file=yml, seq_first=10000, seq_last=10001, mode="sequence")
        store = RunStore(work / "res" / "run.zarr", mode="r")
        counts[name] = [len(store.read_targets(cam, 10000)) for cam in range(4)]
        if name == "soap_bubble":
            assert len(store.read_correspondences(10000)[0]) > 0
    assert all(0 < s <= d for s, d in zip(counts["soap_bubble"], counts["default"]))
