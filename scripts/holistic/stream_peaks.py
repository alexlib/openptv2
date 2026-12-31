"""Bounded raster front end. Pass consecutive strips, one or more lines each."""

import ctypes as ct
from pathlib import Path

import numpy as np

TARGET = np.dtype(
    [
        ("u", "=u4"),
        ("v", "=u4"),
        ("du", "=i2"),
        ("dv", "=i2"),
        ("peak", "u1"),
        ("bg", "u1"),
        ("area", "u1"),
        ("flags", "u1"),
    ]
)


class Raster:
    def __init__(
        self, library, width, height, minimum, contrast, capacity=32768, *, wide=False
    ):
        if not (
            7 <= width <= 65535
            and 7 <= height <= 65535
            and 1 <= contrast <= 255
            and 0 <= minimum <= 255
            and capacity > 0
        ):
            raise ValueError("invalid camera geometry, threshold or capacity")
        lib = ct.CDLL(str(Path(library).resolve()))
        self.scan = lib.peaks
        self.scan.argtypes = (
            [ct.c_void_p] * 2 + [ct.c_int] * 6 + [ct.c_void_p, ct.c_size_t, ct.c_void_p]
        )
        self.scan.restype = ct.c_size_t
        self.wide = int(wide)
        self.w = width
        self.h = height
        self.minimum = minimum
        self.contrast = contrast
        self.lines = np.empty((7, width), np.uint8)
        self.lut = np.log(np.maximum(1, np.arange(256, dtype=np.float32)))
        self.records = np.empty(capacity, TARGET)
        self.y = self.n = 0

    def push(self, strip):
        if (
            strip.ndim != 2
            or strip.shape[1] != self.w
            or strip.dtype != np.uint8
            or not strip.flags.c_contiguous
            or not len(strip)
            or self.y + len(strip) > self.h
        ):
            raise ValueError("expected contiguous uint8 rows within frame")
        start = min(len(self.records), self.n)
        self.n += self.scan(
            strip.ctypes.data,
            self.lines.ctypes.data,
            self.w,
            self.y,
            len(strip),
            self.minimum,
            self.contrast,
            self.wide,
            self.records.ctypes.data + 16 * start,
            len(self.records) - start,
            self.lut.ctypes.data,
        )
        self.y += len(strip)

    def finish(self):
        if self.y != self.h:
            raise ValueError("incomplete raster")
        data = self.records[: self.n].copy()
        self.lines.fill(0)
        dropped = self.n - len(data)
        self.y = self.n = 0
        return data, dropped


def points(data, centroid=False):
    uv = np.column_stack([data["u"], data["v"]]).astype(float)
    if centroid:
        uv += np.column_stack([data["du"], data["dv"]])
    return uv / 256
