"""Keep the particles already in the run store (targets made earlier or by another program)."""

from typing import Any


class Detection:
    """Detects nothing: the correspondence stage matches the stored targets. Replaces the old
    ``pft_version.Existing_Target`` switch."""

    label = "Keep the particles already in the store"
    description = ("Does not search the images: matching uses the particles already stored for these frames "
                   "(from an earlier detection run, or written there by another program).")
    new_targets = False  # the correspondences of these frames stay valid until matching rewrites them

    def __init__(self, ptv: Any = None, exp: Any = None) -> None:
        self.ptv = ptv
        self.exp = exp

    def do_detection(self) -> None:
        st = self.ptv._stage_context(self.exp)
        self.ptv.require_targets(st.store, st.frames, st.num_cams)
        print(f"Keeping the stored particles of {len(st.frames)} frames.")
