"""Contract for openptv2 plugins: three stages, with the run store between them.

A plugin module exposes one or more of:

- ``Detection`` with ``do_detection``: reads the images, writes the targets (particles per camera);
- ``Correspondence`` with ``do_correspondence``: reads the targets, writes correspondences, 3D
  points and ray miss distances. It may use any camera model: nothing in the contract needs the
  ``.ori`` calibration;
- ``Tracking`` with ``do_tracking``: reads those, writes the linkage.

Each class is constructed with two arguments, by position, as ``Cls(pipeline, exp)``: the run
engine (``openptv2.pipeline.ptv``) and the experiment (``Experiment`` or
``ProcessingExperiment``), by :mod:`openptv2.plugins.loader`. Name the first argument
``pipeline`` (ADR-002); older plugins call it ``ptv``, which works too. Plugins should not import
the engine or any GUI toolkit themselves. A detection plugin usually calls
``pipeline.detect_frames(exp, find)``, which reads the images and writes what ``find`` returns.

The old combined ``Sequence`` class is refused: split it into ``Detection`` and, if it matches
cameras its own way, ``Correspondence``.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DetectionPlugin(Protocol):
    def __init__(self, pipeline: Any = None, exp: Any = None) -> None: ...

    def do_detection(self) -> None: ...


@runtime_checkable
class CorrespondencePlugin(Protocol):
    def __init__(self, pipeline: Any = None, exp: Any = None) -> None: ...

    def do_correspondence(self) -> None: ...


@runtime_checkable
class TrackingPlugin(Protocol):
    def __init__(self, pipeline: Any = None, exp: Any = None) -> None: ...

    def do_tracking(self) -> None: ...
