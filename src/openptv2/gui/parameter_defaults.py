"""Deprecated shim: use openptv2.config (see ADR-002)."""

import warnings


def __getattr__(name):
    warnings.warn(
        "openptv2.gui.parameter_defaults is deprecated; use openptv2.config",
        DeprecationWarning,
        stacklevel=2,
    )
    from openptv2.config import parameter_defaults as _m

    return getattr(_m, name)
