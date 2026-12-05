"""Standard detection: the baseline algorithm in the same ``Detection`` contract as every
other method, so callers never special-case it.
"""

from typing import Any


class Detection:
    """Connection to the ptv module is given via ``self.ptv`` and connection
    to the active experiment via ``self.exp``, both injected by the loader.
    """

    label = "Standard: threshold and size limits"
    description = ("Finds the particles in every camera image with the grey thresholds and size limits under "
                   "Particle recognition. Splits each image into four views when the splitter is on (General).")

    def __init__(self, ptv: Any = None, exp: Any = None) -> None:
        self.ptv = ptv
        self.exp = exp

    def do_detection(self) -> None:
        if self.exp is None:
            raise ValueError("No experiment object provided")
        self.ptv.py_detection_loop(self.exp)
