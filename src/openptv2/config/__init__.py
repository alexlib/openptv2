"""Configuration layer for openptv2: experiment container and parameter loading.

Does not import ``gui``.
"""

from openptv2.config.experiment import Experiment
from openptv2.config.parameter_defaults import (
    DEFAULT_CAL_ORI,
    DEFAULT_CRITERIA,
    DEFAULT_CRITERIA_OPTIONAL,
    DEFAULT_DETECT_PLATE,
    DEFAULT_PTV,
    DEFAULT_PTV_OPTIONAL,
    DEFAULT_SEQUENCE,
    DEFAULT_TRACK,
)
from openptv2.config.parameter_manager import ParameterManager
from openptv2.config.parameter_models import AllParams

__all__ = [
    "Experiment",
    "ParameterManager",
    "AllParams",
    "DEFAULT_CAL_ORI",
    "DEFAULT_CRITERIA",
    "DEFAULT_CRITERIA_OPTIONAL",
    "DEFAULT_DETECT_PLATE",
    "DEFAULT_PTV",
    "DEFAULT_PTV_OPTIONAL",
    "DEFAULT_SEQUENCE",
    "DEFAULT_TRACK",
]
