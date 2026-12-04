"""Limits that stopped dense runs (more than 10,000 / 20,000 targets per camera).

See docs/plans/2026-12-04-beyond-20k-targets.md. Each test here uses a scene
denser than the limit it removes.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.ci


# --------------------------------------------------------------------------
# 1. Detection used to stop at 10,000 targets per image, without a warning
# --------------------------------------------------------------------------
def _spot_grid(n_side, pitch=6, size=3, imsize=None):
    """n_side x n_side separate bright square spots, `pitch` px apart."""
    imsize = imsize or n_side * pitch + pitch
    img = np.zeros((imsize, imsize), dtype=np.uint8)
    for r in range(n_side):
        for c in range(n_side):
            y0, x0 = pitch + r * pitch, pitch + c * pitch
            img[y0 : y0 + size, x0 : x0 + size] = 200
    return img


def _tpar():
    from openptv2.parameters import TargetParams

    tpar = TargetParams()
    tpar.set_grey_thresholds(np.array([100, 100, 100, 100], dtype=np.int32))
    tpar.set_max_discontinuity(50)
    tpar.set_pixel_count_bounds((4, 100))
    tpar.set_xsize_bounds((1, 10))
    tpar.set_ysize_bounds((1, 10))
    tpar.set_min_sum_grey(100)
    return tpar


def test_target_recognition_finds_more_than_10000_targets():
    from openptv2.parameters import ControlParams
    from openptv2.segmentation import target_recognition

    img = _spot_grid(200)  # 40,000 spots
    cpar = ControlParams(num_cams=4)
    cpar.set_image_size((img.shape[1], img.shape[0]))

    targets = target_recognition(img, _tpar(), cam=0, cpar=cpar)

    assert len(targets) == 200 * 200
    ys = np.array([t.y for t in targets])
    assert ys.max() > 0.9 * img.shape[0]  # the bottom of the image too


# --------------------------------------------------------------------------
# 2. Tracker frame buffers were sized from particle counts only
# --------------------------------------------------------------------------
class _Spar:
    def get_first(self):
        return 1

    def get_last(self):
        return 2


def test_tracker_buffers_hold_every_target(tmp_path):
    """Cameras usually see more targets than there are particles (ghosts,
    targets seen by one camera). Frame.read refuses a camera with more
    targets than max_targets, so sizing from particles alone stopped runs."""
    from openptv2.storage import RunStore
    from openptv2.tracker import _estimate_max_targets

    store = RunStore(tmp_path / "run.zarr", mode="w")
    n_parts, n_targets = 9000, 24000
    for f in (1, 2):
        store.write_correspondences(f, np.zeros((n_parts, 3)), np.zeros((n_parts, 4), int))
        for c in range(4):
            tg = np.zeros((n_targets if c == 2 else 100, 8))
            tg[:, 7] = -1
            store.write_targets(c, f, tg)

    max_targets = _estimate_max_targets(_Spar(), {}, store)

    assert max_targets >= n_targets


def test_store_counts_targets_without_reading_them(tmp_path):
    from openptv2.storage import RunStore

    store = RunStore(tmp_path / "run.zarr", mode="w")
    store.write_targets(1, 7, np.zeros((321, 8)))
    assert store.num_targets(1, 7) == 321
    assert store.num_targets(0, 7) == 0  # nothing stored
