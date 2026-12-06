
import numpy as np
from skimage.color import rgb2gray
from skimage.util import img_as_ubyte

# rembg (and its ONNX model download) is only imported on first actual use —
# not a core dependency, install with `openptv2[rembg]`.
_session = None


def _get_session():
    global _session
    if _session is None:
        from rembg import new_session

        _session = new_session("u2net")
    return _session


def mask_image(image: np.ndarray, display: bool = False) -> np.ndarray:
    """Mask the image using a simple high pass filter.

    Parameters
    ----------
    img : np.ndarray
        The image to be masked.

    Returns
    -------
    np.ndarray
        The masked image.
    """
    from rembg import remove

    input_data = np.stack([image] * 3, axis=-1) if image.ndim == 2 else image
    result = remove(input_data, session=_get_session())
    result = img_as_ubyte(rgb2gray(result[:, :, :3]))

    return np.asarray(result, dtype=np.uint8)


class Detection:
    """Detection plugin that removes the background with ``rembg`` before
    detection.

    Connection to the ptv module is given via ``self.ptv`` and connection to
    the active experiment via ``self.exp``, both injected by the loader.
    """

    label = "Remove background (rembg) before detection"
    description = "Removes the background of every image with the rembg neural network before the standard particle search. Needs openptv2[rembg]."

    def __init__(self, ptv=None, exp=None):
        self.ptv = ptv
        self.exp = exp

    def do_detection(self):
        self.ptv.detect_frames(
            self.exp, lambda stage, _frame, images: self.ptv.find_particles(stage, [mask_image(i) for i in images]))
