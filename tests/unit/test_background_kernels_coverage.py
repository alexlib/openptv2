"""openptv2.algorithms.background_kernels against numpy; runs compiled and, through
scripts/run_fallback_tests.py, interpreted (docs/pure-python-fallback.md)."""

from __future__ import annotations

import numpy as np
import pytest

from openptv2.algorithms import background_kernels as bk


@pytest.mark.parametrize("rank", [0, 3, 5, 10])
def test_stack_rank_is_numpys_partition(rank):
    stack = np.random.default_rng(rank).integers(0, 256, (11, 6, 9), dtype=np.uint8)
    out = np.empty((6, 9), np.uint8)
    bk.stack_rank(stack, rank, out)
    assert (out == np.partition(stack, rank, axis=0)[rank]).all()


def test_subtract_clip_is_numpys_clip():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (7, 8), dtype=np.uint8)
    background = rng.integers(0, 256, (7, 8), dtype=np.uint8)
    out = np.empty_like(image)
    bk.subtract_clip(image, background, out)
    assert (out == np.clip(image.astype(int) - background, 0, 255)).all()


def test_compiled_flag_is_a_bool():
    assert isinstance(bk.COMPILED, bool)
