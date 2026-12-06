"""Deprecated shim: use ``openptv2.pipeline.calibration`` (see ADR-002)."""

import warnings


def __getattr__(name):
    warnings.warn(
        "openptv2.gui.ptv_calibration is deprecated; use openptv2.pipeline.calibration",
        DeprecationWarning,
        stacklevel=2,
    )
    from openptv2.pipeline import calibration as _m

    return getattr(_m, name)
