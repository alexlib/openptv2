from pathlib import Path

import numpy as np

# rembg (and its ONNX model download) is only imported on first actual use —
# not a core dependency, install with `openptv2[rembg]`.
_session = None


def _get_session():
    global _session
    if _session is None:
        from rembg import new_session

        _session = new_session("u2net")
    return _session


def save_mask_areas(areas_data: list, output_file: Path) -> None:
    """Save mask areas to CSV file.

    Parameters
    ----------
    areas_data : list
        List of dictionaries containing camera number, frame number, and area
    output_file : Path
        Path to output CSV file
    """
    import pandas as pd

    df = pd.DataFrame(areas_data)
    df.to_csv(output_file, index=False)


def mask_image(image: np.ndarray, display: bool = False) -> tuple[np.ndarray, float]:
    """Mask the image using rembg and keep the entire mask.

    Parameters
    ----------
    image : np.ndarray
        The camera image
    display : bool
        Whether to display debug plots

    Returns
    -------
    tuple[np.ndarray, float]
        Masked image and the area of the mask below row 600 in pixels
    """
    from rembg import remove

    input_data = np.stack([image] * 3, axis=-1) if image.ndim == 2 else image
    mask = remove(input_data, session=_get_session(), only_mask=True)

    # Set ROI threshold
    y_threshold = 600

    # Create ROI mask below threshold
    roi_mask = np.zeros_like(mask, dtype=bool)
    roi_mask[y_threshold:, :] = True

    # Calculate area in ROI
    mask_in_roi = np.where(roi_mask, mask, False)
    area = np.sum(mask_in_roi)

    if display:
        import matplotlib.pyplot as plt

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        ax1.imshow(input_data)
        ax1.axhline(y=y_threshold, color="r", linestyle="--")
        ax1.set_title("Original image")

        ax2.imshow(mask)
        ax2.axhline(y=y_threshold, color="r", linestyle="--")
        ax2.set_title("Full mask")

        ax3.imshow(np.where(mask, input_data, 0))
        ax3.axhline(y=y_threshold, color="r", linestyle="--")
        ax3.set_title("Masked image")

        ax4.imshow(np.where(mask_in_roi, input_data, 0))
        ax4.set_title(f"ROI mask (area: {area} pixels)")

        plt.tight_layout()
        plt.show()

    # Apply the mask to the input image
    masked_image = np.where(mask, input_data, 0)
    return masked_image, area


class Detection:
    """Detection plugin that removes the background with ``rembg``, tracks
    the mask area per frame, and writes it to ``res/mask_areas.csv``.

    Connection to the ptv module is given via ``self.ptv`` and connection to
    the active experiment via ``self.exp``, both injected by the loader.
    """

    label = "Remove background (rembg), record mask area"
    description = "Removes the background with rembg, records the mask area of each frame in res/mask_areas.csv, then searches them as the standard method does. Needs openptv2[rembg]."

    def __init__(self, ptv=None, exp=None):
        self.ptv = ptv
        self.exp = exp
        self.areas_data = []  # Store areas data during processing

    def do_detection(self):
        def find(stage, frame, images):
            masked = []
            for i_cam, image in enumerate(images):
                masked_image, area = mask_image(image, display=False)
                self.areas_data.append({"camera": i_cam, "frame": frame, "area": area})
                masked.append(masked_image)
            return self.ptv.find_particles(stage, masked)

        self.ptv.detect_frames(self.exp, find)
        output_file = Path("res/mask_areas.csv")
        save_mask_areas(self.areas_data, output_file)
        print(f"Mask areas saved to {output_file}")
