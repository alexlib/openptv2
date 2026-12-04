"""Deprecated shim: use ``openptv2.config`` (see ADR-002)."""

import warnings


def __getattr__(name):
    warnings.warn(
        "openptv2.gui.experiment is deprecated; use openptv2.config",
        DeprecationWarning,
        stacklevel=2,
    )
    from openptv2.config import experiment as _m

    return getattr(_m, name)
