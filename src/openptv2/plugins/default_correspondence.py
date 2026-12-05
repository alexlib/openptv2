"""Standard correspondence: epipolar matching and triangulation of the stored particles."""

from typing import Any


class Correspondence:
    """Reads the targets of the detection stage from the run store and writes correspondences,
    3D points and ray miss distances (``openptv2.pipeline.ptv.py_correspondence_loop``)."""

    label = "Standard: epipolar matching, 3D positions"
    description = ("Matches the particles across cameras along epipolar lines (Criteria for correspondences), "
                   "with the cameras of the .ori calibration, and computes their 3D positions.")

    def __init__(self, ptv: Any = None, exp: Any = None) -> None:
        self.ptv = ptv
        self.exp = exp

    def do_correspondence(self) -> None:
        if self.exp is None:
            raise ValueError("No experiment object provided")
        self.ptv.py_correspondence_loop(self.exp)
