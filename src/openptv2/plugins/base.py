"""Contract for openptv2 sequence/tracking plugins.

A plugin module exposes a ``Sequence`` class (with ``do_sequence``) and/or a
``Tracking`` class (with ``do_tracking``). Both are constructed with two
arguments, by position, as ``Cls(pipeline, exp)``: the run engine
(``openptv2.pipeline.ptv``) and the experiment (``Experiment`` or
``ProcessingExperiment``), by :mod:`openptv2.plugins.loader`. Name the first
argument ``pipeline`` (ADR-002); older plugins call it ``ptv``, which works too.
Plugins should not import the engine or any GUI toolkit themselves.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SequencePlugin(Protocol):
    def __init__(self, pipeline: Any = None, exp: Any = None) -> None: ...

    def do_sequence(self) -> None: ...


@runtime_checkable
class TrackingPlugin(Protocol):
    def __init__(self, pipeline: Any = None, exp: Any = None) -> None: ...

    def do_tracking(self) -> None: ...
