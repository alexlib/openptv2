
import numpy as np
from skimage import filters, measure, morphology
from skimage.color import label2rgb
from skimage.morphology import binary_dilation, binary_erosion, disk


def mask_image(img: np.ndarray, display: bool = False) -> np.ndarray:
    """Black out everything outside the largest smooth region of a grayscale image."""
    # Apply Gaussian filter to smooth the image
    smoothed_frame = filters.gaussian(img, sigma=5)

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(smoothed_frame)
        plt.show()

    # Apply Otsu's thresholding method to segment the object
    thresh = filters.threshold_otsu(smoothed_frame)
    binary_frame = smoothed_frame > 1.1 * thresh

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(binary_frame)
        plt.show()

    binary_frame_cleared = binary_frame.copy()

    # Remove small bright objects
    cleaned_frame = morphology.remove_small_objects(
        binary_frame_cleared, min_size=100000
    )

    # Apply morphological closing to close the boundary
    closed_cleaned_frame = binary_dilation(cleaned_frame, disk(21))
    closed_cleaned_frame = binary_erosion(closed_cleaned_frame, disk(21))

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(closed_cleaned_frame, cmap="gray")
        plt.title("Closed Boundary of Cleaned Frame")
        plt.show()

    # Fill holes inside the binary frame to remove large black objects
    filled_frame = morphology.remove_small_holes(
        closed_cleaned_frame, area_threshold=2e6
    )

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(filled_frame, cmap="gray")
        plt.title("Binary Frame with Large Black Objects Removed")
        plt.show()

    # Label the segmented regions
    labeled_frame = measure.label(filled_frame)

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(label2rgb(labeled_frame, image=img, bg_label=0))
        plt.title("Color Labeled Frame with Filled Holes")
        plt.show()

    # Find region properties
    regions = measure.regionprops(labeled_frame)

    # Assuming the largest region is the object of interest
    largest_region = max(regions, key=lambda r: r.area)

    # Find the smooth contour that surrounds the largest region
    smooth_contour = morphology.convex_hull_image(largest_region.image)

    # Create an empty image to draw the smooth contour
    smooth_contour_image = np.zeros_like(labeled_frame, dtype=bool)

    # Place the smooth contour in the correct location
    minr, minc, maxr, maxc = largest_region.bbox
    smooth_contour_image[minr:maxr, minc:maxc] = smooth_contour

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(labeled_frame, cmap="jet")
        plt.contour(smooth_contour_image, colors="red", linewidths=2)
        plt.title("Segmented Object with Smooth Contour")
        plt.show()

    # Convert the largest region to a black and white image
    bw_image = np.zeros_like(labeled_frame, dtype=bool)
    bw_image[largest_region.coords[:, 0], largest_region.coords[:, 1]] = True

    # Apply morphological closing to remove sharp spikes
    closed_image = binary_dilation(bw_image, disk(21))
    closed_image = binary_erosion(closed_image, disk(21))

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(closed_image, cmap="gray")
        plt.title("Smooth Boundary without Sharp Spikes")
        plt.show()

    # Create a masked image of the same size as the input image
    masked_image = np.zeros_like(img, dtype=np.uint8)
    # Mask out (black) everything outside of closed_image
    masked_image[closed_image] = img[closed_image]

    if display:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.imshow(masked_image)
        plt.show()

    return masked_image


class Detection:
    """Detection plugin that masks each frame to its largest smooth contour
    before detection.

    Connection to the ptv module is given via ``self.ptv`` and connection to
    the active experiment via ``self.exp``, both injected by the loader.
    """

    label = "Contour mask: keep only the largest smooth region"

    def __init__(self, ptv=None, exp=None):
        self.ptv = ptv
        self.exp = exp

    def do_detection(self):
        self.ptv.detect_frames(
            self.exp, lambda stage, _frame, images: self.ptv.find_particles(stage, [mask_image(i) for i in images]))
