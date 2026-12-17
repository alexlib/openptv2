"""The experiment model with traits, for the GUI's tree and dialogs.

The model itself lives in ``openptv2.config.experiment`` and is toolkit-free
(ADR-002; docs/plans/archive/2026-12-04-yaml-source-of-truth.md, decision 17). The GUI
needs traits objects for its TreeEditor (``node_for=[Experiment]``,
``children="paramsets"``), so this module subclasses the model and declares the
same fields as traits; the methods are the model's, shared with batch.

Without traits (an install without the ``gui`` extra) this module gives the
plain model classes, so that older headless code importing them from here keeps
working; new code imports them from ``openptv2.config.experiment``.
"""

from openptv2.config import experiment as _model

try:
    from traits.api import Any, HasTraits, Instance, List, Str
except ModuleNotFoundError:  # headless install: the plain model
    Paramset = _model.Paramset
    Experiment = _model.Experiment
else:
    from openptv2.config.parameter_manager import ParameterManager

    class Paramset(_model.Paramset, HasTraits):  # type: ignore[no-redef]
        name = Str()
        yaml_path = Any()

    class Experiment(_model.Experiment, HasTraits):  # type: ignore[no-redef]
        _paramset_cls = Paramset

        active_params = Instance(Paramset)
        paramsets = List(Instance(Paramset))
        pm = Instance(ParameterManager)
