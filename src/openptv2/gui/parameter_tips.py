"""Hover tips for the hand-written fields of Main parameters: what each does and when to change it.

Keyed by the dialog's trait name: (YAML key, tip). The tips of a plugin's own options come
from its ``Params`` declaration instead. ``docs/gui-parameter-reference.md`` is generated
from both (``scripts/gui_reference.py``), so the documentation says what the hover says.
"""

from __future__ import annotations

import textwrap

MAIN_TIPS: dict[str, tuple[str, str]] = {
    # General
    "Num_Cam": ("num_cams", "How many cameras the rig has (1 to 4)."),
    "Splitter": ("ptv.splitter",
                 "One sensor records all four views (an image splitter): every frame is one image, cut into four "
                 "views before detection. Uses the image name of camera 1 only. Calibration has its own switch "
                 "(Calibration parameters)."),
    "Splitter_Order": ("ptv.splitter_order",
                       "Which camera each quadrant is, in the order top-left, top-right, bottom-left, bottom-right. "
                       "Calibration uses the same order."),
    "Accept_OnlyAllCameras": ("ptv.allcam_flag",
                              "Keep only points seen by every camera: fewest ghost points, but particles hidden "
                              "in one camera are lost. Off for most experiments."),
    "pair_Flag": ("ptv.pair_flag",
                  "Also accept points seen by only two cameras: more points, but more ghosts (two rays always "
                  "nearly meet). Useful with 2-3 cameras or when particles are often hidden."),
    "Triangulation": ("ptv.triangulation",
                      "How a 3D point is computed from its camera rays. lsq: the point nearest to all rays "
                      "(recommended; never worse than pairs in our tests, better with opposite cameras). pairs: the "
                      "classic average of pairwise midpoints. weighted: pairs weighted by the angle between rays."),
    "Name_1_Image": ("ptv.img_name", "Image of camera 1 shown after Start, used to check detection."),
    "Name_2_Image": ("ptv.img_name", "Image of camera 2 shown after Start, used to check detection."),
    "Name_3_Image": ("ptv.img_name", "Image of camera 3 shown after Start, used to check detection."),
    "Name_4_Image": ("ptv.img_name", "Image of camera 4 shown after Start, used to check detection."),
    "Cali_1_Image": ("ptv.img_cal", "Calibration of camera 1: the base name of its .ori and .addpar files."),
    "Cali_2_Image": ("ptv.img_cal", "Calibration of camera 2: the base name of its .ori and .addpar files."),
    "Cali_3_Image": ("ptv.img_cal", "Calibration of camera 3: the base name of its .ori and .addpar files."),
    "Cali_4_Image": ("ptv.img_cal", "Calibration of camera 4: the base name of its .ori and .addpar files."),
    "Refr_Air": ("ptv.mmp_n1", "Refractive index where the cameras are (air: 1.0)."),
    "Refr_Glass": ("ptv.mmp_n2", "Refractive index of the window (glass about 1.5, acrylic 1.49)."),
    "Refr_Water": ("ptv.mmp_n3", "Refractive index of the fluid (water 1.33). Equal to air for no refraction."),
    "Thick_Glass": ("ptv.mmp_d", "Thickness of the window [mm]."),
    # Particle recognition
    "Gray_Tresh_1": ("targ_rec.gvthres", "Grey threshold of camera 1: pixels brighter than this (after the high-pass) "
                     "can belong to a particle. Set just above the background noise; check with Detection."),
    "Gray_Tresh_2": ("targ_rec.gvthres", "Grey threshold of camera 2 (see camera 1)."),
    "Gray_Tresh_3": ("targ_rec.gvthres", "Grey threshold of camera 3 (see camera 1)."),
    "Gray_Tresh_4": ("targ_rec.gvthres", "Grey threshold of camera 4 (see camera 1)."),
    "Min_Npix": ("targ_rec.nnmin", "Smallest particle, in pixels: smaller blobs are noise and dropped."),
    "Max_Npix": ("targ_rec.nnmax", "Largest particle, in pixels: larger blobs (reflections, bubbles) are dropped."),
    "Min_Npix_x": ("targ_rec.nxmin", "Smallest width of a particle [px]."),
    "Max_Npix_x": ("targ_rec.nxmax", "Largest width of a particle [px]."),
    "Min_Npix_y": ("targ_rec.nymin", "Smallest height of a particle [px]."),
    "Max_Npix_y": ("targ_rec.nymax", "Largest height of a particle [px]."),
    "Sum_Grey": ("targ_rec.sumg_min", "Smallest total brightness of a particle (sum of its grey values): drops "
                 "faint noise blobs."),
    "Tol_Disc": ("targ_rec.disco", "How much the brightness may rise again inside one blob before it is split "
                 "into two particles. Smaller: touching particles are split; larger: they stay one blob."),
    "Size_Cross": ("targ_rec.cr_sz", "Size of the crosses that mark detected particles [px]."),
    "Subtr_Mask": ("masking.mask_flag", "Subtract a fixed background image from every frame before detection "
                   "(walls, reflections that never move)."),
    "Base_Name_Mask": ("masking.mask_base_name", "The background images, with %d for the camera number "
                       "(e.g. img/background_%d.tif)."),
    "Existing_Target": ("pft_version.Existing_Target", "Read the detections from existing *_targets files instead "
                        "of detecting again (e.g. targets made by another program)."),
    "HighPass": ("ptv.hp_flag", "Remove slow brightness changes (uneven light) before detection. On for most "
                 "images; off if the background is already black."),
    "Negative": ("ptv.negative", "The particles are dark on a bright background: invert the images first."),
    # Sequence
    "Seq_First": ("sequence.first", "First frame to process."),
    "Seq_Last": ("sequence.last", "Last frame to process. Try a few frames first, then the whole recording."),
    "Basename_1_Seq": ("sequence.base_name", "Image names of camera 1, with %d for the frame number "
                       "(e.g. img/cam1.%d or img/cam1_%05d.tif)."),
    "Basename_2_Seq": ("sequence.base_name", "Image names of camera 2 (see camera 1). Not used in splitter mode."),
    "Basename_3_Seq": ("sequence.base_name", "Image names of camera 3 (see camera 1). Not used in splitter mode."),
    "Basename_4_Seq": ("sequence.base_name", "Image names of camera 4 (see camera 1). Not used in splitter mode."),
    "Parallel_Preprocess": ("ptv.parallel_preprocess", "Read and filter the images of the frames in parallel "
                            "processes (faster on long recordings; same result)."),
    "Num_Workers": ("ptv.num_workers", "Processes for the parallel preprocessing; 0 = as many as the computer has."),
    # Observation volume
    "Xmin": ("criteria.X_lay", "Left end of the measured volume along x [mm]."),
    "Xmax": ("criteria.X_lay", "Right end of the measured volume along x [mm]."),
    "Zmin1": ("criteria.Zmin_lay", "Nearest depth (z) of the volume at the left end [mm]. Matching searches only "
              "between the nearest and farthest depth: cover the lit volume with a small margin. Too large: more "
              "ghosts and slower; too small: particles near the edges are lost."),
    "Zmin2": ("criteria.Zmin_lay", "Nearest depth (z) of the volume at the right end [mm]."),
    "Zmax1": ("criteria.Zmax_lay", "Farthest depth (z) of the volume at the left end [mm]."),
    "Zmax2": ("criteria.Zmax_lay", "Farthest depth (z) of the volume at the right end [mm]."),
    # Criteria for correspondences
    "Min_Corr_nx": ("criteria.cnx", "Smallest ratio (0-1) of the particle widths in two cameras for a match. "
                    "Near 0 accepts any; raise it to reject candidates whose size differs a lot."),
    "Min_Corr_ny": ("criteria.cny", "Smallest ratio (0-1) of the particle heights in two cameras for a match."),
    "Min_Corr_npix": ("criteria.cn", "Smallest ratio (0-1) of the particle sizes (pixels) in two cameras."),
    "Sum_gv": ("criteria.csumg", "Smallest ratio (0-1) of the particle brightness in two cameras."),
    "Min_Weight_corr": ("criteria.corrmin", "Smallest total match quality to accept a combination of cameras; "
                        "raise it to drop weak matches (ghosts), lower it to keep more points."),
    "Tol_Band": ("criteria.eps0", "Half-width of the band around the epipolar line in which candidates are "
                 "searched [mm on the sensor]. A few times the calibration's reprojection error: too small "
                 "misses matches, too large makes ghosts."),
    "Shared_Pass": ("ptv.shared_pass", "Second matching pass for particles that overlap in an image (one blob "
                    "holds two). More points and longer tracks when 'Suggest from my data' (Tracking parameters) "
                    "reports 10 % shared blobs or more; nothing changes on clean data. +10-30 % matching time."),
    "Light_Check": ("ptv.light_check", "Drop points seen by all cameras but one when the missing camera shows no "
                    "light there (a ghost). Goes with the shared-blob pass; removes 8-10 % of the points on real "
                    "recordings, some of them real."),
}


def tip(name: str, width: int = 70) -> str:
    """The hover text for a Main parameters field, wrapped (Qt does not wrap plain tooltips)."""
    key, text = MAIN_TIPS[name]
    return textwrap.fill(f"{text} [YAML: {key}]", width)


def wrap(text: str, width: int = 70) -> str:
    return textwrap.fill(text, width) if text else ""


#: The fields of each Main parameters tab, in the dialog's order (for the generated reference).
MAIN_TABS: dict[str, tuple[str, ...]] = {
    "General": ("Num_Cam", "Splitter", "Splitter_Order", "Accept_OnlyAllCameras", "pair_Flag", "Triangulation",
                "Name_1_Image", "Name_2_Image", "Name_3_Image", "Name_4_Image",
                "Cali_1_Image", "Cali_2_Image", "Cali_3_Image", "Cali_4_Image"),
    "Refractive Indices": ("Refr_Air", "Refr_Glass", "Refr_Water", "Thick_Glass"),
    "Particle recognition": ("Gray_Tresh_1", "Gray_Tresh_2", "Gray_Tresh_3", "Gray_Tresh_4", "Min_Npix", "Max_Npix",
                             "Min_Npix_x", "Max_Npix_x", "Min_Npix_y", "Max_Npix_y", "Sum_Grey", "Tol_Disc",
                             "Size_Cross", "Subtr_Mask", "Base_Name_Mask", "Existing_Target", "HighPass", "Negative"),
    "Sequence": ("Seq_First", "Seq_Last", "Basename_1_Seq", "Basename_2_Seq", "Basename_3_Seq", "Basename_4_Seq",
                 "Parallel_Preprocess", "Num_Workers"),
    "Observation Volume": ("Xmin", "Xmax", "Zmin1", "Zmin2", "Zmax1", "Zmax2"),
    "Criteria for correspondences": ("Min_Corr_nx", "Min_Corr_ny", "Min_Corr_npix", "Sum_gv", "Min_Weight_corr",
                                     "Tol_Band", "Shared_Pass", "Light_Check"),
}
