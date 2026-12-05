"""Runner for the two image-or-3D trackers that work on the C-style tracker object.

``trackcorr``  the legacy algorithm: predict, project into every camera, search the 2D targets.
``fast_3d``    links the triangulated 3D points only (optional soft epipolar penalty, ``epi_weight``).

Both take ``direction`` (forward | both) and ``postprocess`` from the one tracker setup
(``openptv2.tracking_setup``, documented in ``docs/trackers.md``). ``two_phase`` has its own plugin.
"""

from typing import Any

from pydantic import BaseModel, Field
from pydantic.json_schema import JsonDict

from openptv2.tracking_setup import tracking_setup_for

_LINK: JsonDict = {"group": "Linking"}
_CORR: JsonDict = {"group": "Corrective pass"}


class _CorrectiveParams(BaseModel):
    """The ``track`` keys trackcorr and fast_3d share."""

    postprocess: bool = Field(True, title="Post-process", json_schema_extra=_LINK,
                              description="After linking, keep a link only if it is found from both ends "
                                          "(reciprocity) and bridge short gaps. Keep it on; switch off only to "
                                          "compare with raw links.")
    corrective_passes: int = Field(0, ge=0, title="Corrective passes (0 = off)", json_schema_extra=_CORR,
                                   description="After tracking, extend tracks into detections the sequence step "
                                               "left unused: each track end is predicted into the next frame and "
                                               "free blobs there are matched again. Longer tracks; 1 pass is "
                                               "usually enough. Needs the run store (not ASCII files).")
    corrective_release_ghosts: bool = Field(True, title="Release ghosts", json_schema_extra=_CORR,
                                            description="Blobs used only by points no track accepted (mostly "
                                                        "ghosts) count as free, so a track can take them.")
    corrective_forward: bool = Field(True, title="Extend track ends too", json_schema_extra=_CORR,
                                     description="Extend tracks forward from where they end, not only backward "
                                                 "from where they start.")


class TrackcorrParams(_CorrectiveParams):
    """The ``track`` keys of trackcorr (docs/trackers.md)."""

    flagNewParticles: bool = Field(True, title="Add particles", json_schema_extra=_LINK,
                                   description="Where a track's prediction finds unused detections in the images "
                                               "but no 3D point, add a new point there. Part of the legacy "
                                               "algorithm; keep on to reproduce old OpenPTV results.")


class Fast3DParams(_CorrectiveParams):
    """The ``track`` keys of fast_3d (docs/trackers.md)."""

    epi_weight: float = Field(0.0, ge=0, title="Epipolar penalty (0 = off)", json_schema_extra=_LINK,
                              description="Add a penalty for links whose points disagree with the camera images "
                                          "(the old 'hybrid' tracker: 1). Measured effect is tiny; keep 0.")
    accel_gate: bool = Field(False, title="Limit by largest turn and velocity change", json_schema_extra=_LINK,
                             description="Also refuse links beyond the largest turn and velocity change of the "
                                         "search box. Off: only the six displacement bounds limit the links. "
                                         "Switch on with a loose velocity change taken from a first run; a "
                                         "tight one loses true links.")


def _report(stats: dict) -> None:
    print(
        f"Post-process links: {stats.get('links_before', 0)} -> "
        f"{stats.get('links_after', 0)}"
    )


class Tracking:
    """Connection to the ptv module is given via ``self.ptv`` and connection
    to the active experiment via ``self.exp``, both injected by the loader.
    """

    params_section = "track"
    Params = {"trackcorr": TrackcorrParams, "fast_3d": Fast3DParams}

    def __init__(self, ptv=None, exp=None):
        self.ptv = ptv
        self.exp = exp

    @staticmethod
    def _reversed_pass(tracker: Any) -> None:
        """Backward half of ``direction: both`` for fast_3d: the same tracker on mirrored frame numbers,
        merged with the forward links (Forward-First), as two_phase does. Measured better than the C-style
        backward on all three benchmark cases (docs/trackers.md). trackcorr keeps the legacy backward."""
        from openptv2.reversed_pass import merge_reversed_pass

        store = getattr(tracker, "_store", None)
        if store is None:
            tracker.full_backward()
            return
        first, last = tracker._spar.get_first(), tracker._spar.get_last()
        stats = merge_reversed_pass(
            store, first, last, lambda rev: tracker.clone_for_store(rev).full_forward_3d()
        )
        print(
            f"Reversed pass links: forward {stats['forward']}, backward {stats['backward']}, "
            f"merged {stats['merged']}"
        )

    def do_tracking(self) -> None:
        if self.exp is None:
            raise ValueError("No experiment object provided")

        tracker = self.ptv.py_trackcorr_init(self.exp)
        # Side effect required for GUI "Track back"/postprocessing, which
        # reads mainGui.tracker after a forward-tracking run.
        self.exp.tracker = tracker

        pm = getattr(self.exp, "pm", None)
        if pm is None and hasattr(self.exp, "exp1"):
            pm = getattr(self.exp.exp1, "pm", None)
        track_cfg = pm.parameters.get("track", {}) if pm else {}

        setup = tracking_setup_for(self.exp)
        both = setup.both_directions
        label = "forward + backward" if both else "forward"

        if setup.tracker == "fast_3d" or getattr(self.exp, "track3d", False):
            print(
                f"Running fast_3d tracking ({label}, epi_weight {setup.epi_weight:g}, "
                f"accel_gate {setup.accel_gate})..."
            )
            tracker.w_epi = float(setup.epi_weight)
            tracker.gate_dacc = bool(setup.accel_gate)
            tracker.full_forward_3d()
            if both:
                self._reversed_pass(tracker)
            if setup.postprocess:
                _report(tracker.postprocess())
        else:
            print(f"Running trackcorr tracking, legacy algorithm ({label})...")
            tracker.full_forward()
            if both:
                tracker.full_backward()
            if setup.postprocess:
                _report(tracker.postprocess(reciprocity=both))

        from openptv2.track_assisted import run_configured_corrective_pass

        run_configured_corrective_pass(self.exp, tracker, track_cfg)
