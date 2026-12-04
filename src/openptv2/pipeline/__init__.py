"""Headless pipeline for openptv2.

Detection -> correspondence -> triangulation -> tracking -> store.
This package does not import ``gui``; see ADR-002.
"""

from typing import Any

from openptv2.pipeline.ptv import (
    _open_run_store,
    _resolve_experiment_params,
    py_sequence_loop,
    py_start_proc_c,
    read_frame_images,
    run_sequence_plugin,
    run_tracking_plugin,
    simple_highpass,
    target_recognition,
    write_targets,
)


def run(exp: Any) -> Any:
    """Run the sequence over an experiment's frame range.

    ``exp`` is an ``Experiment`` (or any object with ``pm`` / ``exp1.pm``).
    Returns the ``RunStore`` written to, or ``None`` if there is none.
    """
    py_sequence_loop(exp)
    return None


__all__ = [
    "run",
    "py_sequence_loop",
    "py_start_proc_c",
    "read_frame_images",
    "run_sequence_plugin",
    "run_tracking_plugin",
    "simple_highpass",
    "target_recognition",
    "write_targets",
    "_open_run_store",
    "_resolve_experiment_params",
]
