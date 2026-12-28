"""Background subtraction (``masking`` section) before detection: docs/plans/archive/2026-12-11-background-creator.md."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from imageio.v3 import imwrite

from openptv2.pipeline import ptv


class _Params:
    """The parameter sections ``read_frame_images`` reads, plus the YAML folder."""

    def __init__(self, folder: Path | None, **sections):
        self._sections = sections
        if folder is not None:
            self.exp_path = folder

    def get_parameter(self, name):
        return self._sections.get(name) or {}


def _case(tmp_path: Path, mask_base_name: str, n_cams: int = 2, bg_index_base: int = 1) -> list[str]:
    """Frame 1 of ``n_cams`` cameras: a flat image of grey 10 with one particle (grey 200); backgrounds of grey 20
    with a brighter wall (grey 60) in the first rows."""
    (tmp_path / "img").mkdir()
    (tmp_path / "bg").mkdir()
    bases = []
    for c in range(n_cams):
        img = np.full((32, 32), 10, np.uint8)
        img[16, 16] = 200
        imwrite(tmp_path / "img" / f"cam{c + 1}.1.tif", img)
        bases.append(str(tmp_path / "img" / f"cam{c + 1}.%d.tif"))
        bg = np.full((32, 32), 20, np.uint8)
        bg[:4] = 60
        name = mask_base_name.replace("%d", str(c + bg_index_base)).replace("#", str(c + bg_index_base))
        imwrite(tmp_path / name, bg)
    return bases


def test_pixels_darker_than_the_background_stay_dark(tmp_path, monkeypatch):
    """The image (10) is darker than the background (20) almost everywhere: the result must be 0 there, not 246
    (uint8 subtraction wrapped around before the clip)."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    images = ptv.read_frame_images(pm, bases, 2, 1)
    for img in images:
        assert img.dtype == np.uint8
        assert img[30, 30] == 0
        assert img[0, 0] == 0
        assert img[16, 16] == 180


def test_relative_names_are_read_from_the_yaml_folder(tmp_path, monkeypatch):
    """``mask_base_name`` relative to the YAML folder works from any working directory."""
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[0][16, 16] == 180


def test_hash_means_camera_index_from_zero(tmp_path, monkeypatch):
    """Old GUI parameter sets use ``#`` for the camera index counted from 0."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam#.tif", bg_index_base=0)
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam#.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[1][16, 16] == 180


def test_a_missing_background_is_an_error(tmp_path, monkeypatch):
    """A background that cannot be read stops the run instead of silently detecting on the raw image."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/missing_%d.tif"})
    with pytest.raises(FileNotFoundError, match="missing_1.tif"):
        ptv.read_frame_images(pm, bases, 2, 1)


def test_a_background_of_another_size_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    imwrite(tmp_path / "bg" / "bg_cam1.tif", np.zeros((16, 16), np.uint8))
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    with pytest.raises(ValueError, match="size"):
        ptv.read_frame_images(pm, bases, 2, 1)


def test_a_16_bit_background_is_on_the_images_grey_scale(tmp_path, monkeypatch):
    """Images are read as 8-bit; a 16-bit background file is brought to the same scale, not subtracted raw."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    for c in (1, 2):
        imwrite(tmp_path / "bg" / f"bg_cam{c}.tif", np.full((32, 32), 20 * 257, np.uint16))
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": True, "mask_base_name": "bg/bg_cam%d.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[0][16, 16] == 180


def test_no_subtraction_when_the_flag_is_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    pm = _Params(tmp_path, ptv={}, masking={"mask_flag": False, "mask_base_name": "bg/missing_%d.tif"})
    assert ptv.read_frame_images(pm, bases, 2, 1)[0][16, 16] == 200


# ------------------------------------------------------------------------------------------- the median background

from openptv2 import background as bgm  # noqa: E402


def test_stack_percentile_median_and_20th():
    stack = np.random.default_rng(3).integers(0, 256, (21, 5, 7), dtype=np.uint8)
    assert (bgm.stack_percentile(stack, 50) == np.median(stack, axis=0)).all()  # odd N: the middle value
    assert (bgm.stack_percentile(stack, 20) == np.sort(stack, axis=0)[4]).all()


def test_subtract_background_matches_signed_numpy():
    rng = np.random.default_rng(4)
    a, b = rng.integers(0, 256, (2, 9, 11), dtype=np.uint8)
    assert (bgm.subtract_background(a, b) == np.clip(a.astype(int) - b, 0, 255)).all()


def test_sample_frames_spread_through_the_recording():
    frames = bgm.sample_frames(range(1, 1001), 60)
    assert frames[0] == 1 and frames[-1] == 1000 and len(frames) == 60
    assert bgm.sample_frames([5, 6, 8], 60) == [5, 6, 8]  # a missing frame is never asked for


class _PM:
    """What the creator reads from a ParameterManager."""

    def __init__(self, folder: Path, n_frames: int, **masking):
        self.exp_path = folder
        self.num_cams = 2
        self.parameters = {
            "sequence": {"first": 1, "last": n_frames, "base_name": ["img/cam1.%d.tif", "img/cam2.%d.tif"]},
            "ptv": {},
            "masking": {"median_background": True, **masking},
        }

    def get_parameter(self, name):
        return self.parameters.get(name) or {}


SCENE = (np.arange(24 * 32).reshape(24, 32) % 50 + 20).astype(np.uint8)  # a static scene of 20..69


def _run(tmp_path: Path, n_frames: int) -> None:
    """``n_frames`` frames of 2 cameras: the static scene, plus one bright particle that moves one pixel per frame."""
    (tmp_path / "img").mkdir()
    for f in range(1, n_frames + 1):
        for c in (1, 2):
            img = SCENE.copy()
            img[12, f % 32] = 250
            imwrite(tmp_path / "img" / f"cam{c}.{f}.tif", img)


def test_the_median_background_is_the_scene_without_the_particle(tmp_path):
    _run(tmp_path, 25)
    pm = _PM(tmp_path, 25)
    assert bgm.ensure_background(pm, log=lambda _: None)
    for c in (1, 2):
        bg = bgm.read_background(tmp_path / "background" / f"bg_cam{c}.tif")
        assert (bg == SCENE).all()
    assert bgm.background_is_current(pm)
    assert not bgm.ensure_background(pm, log=lambda _: None)  # already current: not rebuilt


def test_a_settings_change_rebuilds_the_background(tmp_path):
    _run(tmp_path, 25)
    pm = _PM(tmp_path, 25)
    bgm.ensure_background(pm, log=lambda _: None)
    pm.parameters["masking"]["background_percentile"] = 20.0
    assert not bgm.background_is_current(pm)
    assert bgm.ensure_background(pm, log=lambda _: None)


def test_fewer_than_20_frames_are_refused_unless_allowed(tmp_path):
    _run(tmp_path, 8)
    with pytest.raises(ValueError, match="at least 20"):
        bgm.ensure_background(_PM(tmp_path, 8), log=lambda _: None)
    assert not (tmp_path / "background").exists()
    assert bgm.ensure_background(_PM(tmp_path, 8, background_allow_few_frames=True), log=lambda _: None)


def test_the_median_background_is_subtracted_when_reading_frames(tmp_path, monkeypatch):
    _run(tmp_path, 25)
    pm = _PM(tmp_path, 25)
    bgm.ensure_background(pm, log=lambda _: None)
    monkeypatch.chdir(tmp_path)
    images = ptv.read_frame_images(pm, [str(tmp_path / "img" / "cam1.%d.tif"), str(tmp_path / "img" / "cam2.%d.tif")],
                                   2, 3)
    assert images[0][12, 3] == 250 - SCENE[12, 3]
    assert images[0].sum() == 250 - SCENE[12, 3]  # nothing else left


def test_a_missing_median_background_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="openptv2-background"):
        bgm.subtract_camera_background(np.zeros((4, 4), np.uint8), {"median_background": True}, 0, tmp_path)


def _ptv_params_for_preprocess(hp_flag):
    return {
        "imx": 40, "imy": 40, "hp_flag": hp_flag, "pix_x": 0.012, "pix_y": 0.012,
        "allcam_flag": 0, "tiff_flag": 0, "chfield": 0,
        "mmp_n1": 1.0, "mmp_n2": 1.33, "mmp_d": 1.0, "mmp_n3": 1.0,
        "img_cal": ["cal/cam0.tif"], "highpass_size": 5,
    }


def test_py_pre_processing_c_respects_hp_flag():
    img = np.zeros((40, 40), np.uint8)
    img[10:30, 10:30] = 100  # a bright square: the high-pass keeps only its rim
    (raw,) = ptv.py_pre_processing_c(1, [img], _ptv_params_for_preprocess(0))
    assert np.array_equal(raw, img) and raw is not img
    (hp,) = ptv.py_pre_processing_c(1, [img], _ptv_params_for_preprocess(1))
    assert hp[20, 20] < 100


def test_detection_image_respects_hp_flag_off():
    # A bare ControlParams defaults hp_flag to 0 (ControlPar.__init__); that is
    # the "off" case, not an unset flag. Every production caller sets it via
    # _populate_cpar from the YAML (default True), so only hp_flag: false
    # experiments hit this -- and they must get the raw image, not a high-pass.
    from openptv2.parameters import ControlParams

    img = np.zeros((40, 40), np.uint8)
    img[10:30, 10:30] = 100
    cpar = ControlParams(1)
    cpar.set_image_size((40, 40))
    assert cpar.get_hp_flag() == 0
    assert ptv.detection_image(img, cpar, 5, {}) is img


def test_no_high_pass_after_a_background():
    from openptv2.parameters import ControlParams

    img = np.zeros((40, 40), np.uint8)
    img[10:30, 10:30] = 100  # a bright square: the high-pass keeps only its rim
    cpar = ControlParams(1)
    cpar.set_image_size((40, 40))
    cpar.set_hp_flag(1)  # bare ControlParams defaults hp_flag to 0
    hp = ptv.detection_image(img, cpar, 5, {})
    assert hp[20, 20] < 100
    for masking in ({"median_background": True}, {"mask_flag": True, "mask_base_name": "x%d.tif"}):
        assert ptv.detection_image(img, cpar, 5, masking) is img


def test_the_command_refuses_a_short_run():
    """test_cavity has 4 frames: the command stops before writing anything."""
    yaml = Path(__file__).resolve().parents[2] / "test_data" / "test_cavity" / "parameters_Run1.yaml"
    assert bgm.main([str(yaml)]) == 2
    assert not (yaml.parent / "background").exists()


def test_the_background_comes_from_the_whole_recording_not_the_run(tmp_path):
    """A short test run (frames 3..5 of 25 on disk) builds from all 25 frames, and changing the run's range neither
    refuses nor rebuilds it."""
    _run(tmp_path, 25)
    pm = _PM(tmp_path, 25)
    pm.parameters["sequence"].update(first=3, last=5)
    assert bgm.recording_frames(pm) == list(range(1, 26))
    assert bgm.ensure_background(pm, log=lambda _: None)
    assert (bgm.read_background(tmp_path / "background" / "bg_cam1.tif") == SCENE).all()
    pm.parameters["sequence"].update(first=10, last=12)
    assert bgm.background_is_current(pm)
    assert not bgm.ensure_background(pm, log=lambda _: None)


def test_only_frames_every_camera_has_count(tmp_path):
    _run(tmp_path, 25)
    (tmp_path / "img" / "cam2.7.tif").unlink()
    assert 7 not in bgm.recording_frames(_PM(tmp_path, 25))


def test_an_unreadable_image_names_its_file(tmp_path, monkeypatch):
    """A truncated TIFF (as one frame of a real recording was) stops the run with the file's name in the message."""
    monkeypatch.chdir(tmp_path)
    bases = _case(tmp_path, "bg/bg_cam%d.tif")
    good = (tmp_path / "img" / "cam2.1.tif").read_bytes()
    (tmp_path / "img" / "cam2.1.tif").write_bytes(good[: len(good) // 3])
    pm = _Params(tmp_path, ptv={}, masking={})
    with pytest.raises(ValueError, match="cam2.1.tif"):
        ptv.read_frame_images(pm, bases, 2, 1)


def test_building_records_the_camera_noise_and_suggests_a_threshold(tmp_path):
    """background.json holds each camera's noise after subtraction; the suggestion is 3 x noise, at least 3."""
    import json

    _run(tmp_path, 25)
    pm = _PM(tmp_path, 25)
    messages = []
    bgm.ensure_background(pm, log=messages.append)
    info = json.loads((tmp_path / "background" / "background.json").read_text())
    assert len(info["noise_grey"]) == 2 and all(n >= 0 for n in info["noise_grey"])
    assert info["suggested_threshold"] == [3, 3]  # a scene with no noise: the floor
    assert any("suggested" in m and "gvthres" in m for m in messages)
    assert bgm.suggested_threshold(0.8) == 3 and bgm.suggested_threshold(1.6) == 5
