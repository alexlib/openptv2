"""Deprecated shim: use ``openptv2.pipeline`` (see ADR-002)."""

import warnings


def __getattr__(name):
    warnings.warn(
        "openptv2.gui.ptv is deprecated; use openptv2.pipeline (or openptv2.pipeline.ptv)",
        DeprecationWarning,
        stacklevel=2,
    )
    from openptv2.pipeline import ptv as _m

    return getattr(_m, name)
