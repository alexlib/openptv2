"""Compiled kernels for the median background (docs/plans/archive/2026-12-11-background-creator.md).

``stack_rank``: per pixel, the ``rank``-th smallest grey level of a stack of 8-bit frames (rank (n-1)/2 is the median),
found by counting the 256 grey levels instead of sorting: one pass over the stack, row by row, without the GIL.
``subtract_clip``: ``image - background`` clipped to 0..255, without the GIL.
The same numbers as ``numpy.partition(stack, rank, axis=0)[rank]`` and ``numpy.clip(image.astype(int) - background,
0, 255)``; callers use those when the module is not compiled (``COMPILED``).
"""

import cython
import numpy as np

COMPILED: bool = cython.compiled


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def stack_rank(stack: cython.uchar[:, :, ::1], rank: cython.int, out: cython.uchar[:, ::1]) -> cython.void:
    """Fill ``out`` (H, W) with the ``rank``-th smallest (from 0) of ``stack[:, y, x]`` for a stack (N, H, W)."""
    n: cython.int = stack.shape[0]
    h: cython.int = stack.shape[1]
    w: cython.int = stack.shape[2]
    counts_arr = np.zeros((w, 256), dtype=np.int32)
    counts: cython.int[:, ::1] = counts_arr
    y: cython.int
    x: cython.int
    k: cython.int
    g: cython.int
    acc: cython.int
    with cython.nogil:
        for y in range(h):
            for x in range(w):
                for g in range(256):
                    counts[x, g] = 0
            for k in range(n):  # frame by frame: each row of a frame is read in order
                for x in range(w):
                    counts[x, stack[k, y, x]] += 1
            for x in range(w):
                acc = 0
                for g in range(256):
                    acc += counts[x, g]
                    if acc > rank:
                        out[y, x] = g
                        break


@cython.ccall
@cython.boundscheck(False)
@cython.wraparound(False)
def subtract_clip(image: cython.uchar[:, ::1], background: cython.uchar[:, ::1], out: cython.uchar[:, ::1]) -> cython.void:
    """Fill ``out`` with ``image - background``, 0 where the image is darker than the background."""
    h: cython.int = image.shape[0]
    w: cython.int = image.shape[1]
    y: cython.int
    x: cython.int
    d: cython.int
    with cython.nogil:
        for y in range(h):
            for x in range(w):
                d = cython.cast(cython.int, image[y, x]) - cython.cast(cython.int, background[y, x])
                out[y, x] = d if d > 0 else 0
