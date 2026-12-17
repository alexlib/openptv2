"""Hover tips for the hand-written fields of the parameter dialogs: what each does and when to change it.

``MAIN_TIPS`` (Main parameters) and ``CAL_TIPS`` (Calibration parameters), keyed by the dialog's
trait name: (YAML key, tip). The tips of a plugin's own options come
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
    "Cali_1_Image": ("ptv.img_cal", "Calibration of camera 1 for parameter sets without cal_ori.img_ori: the base name of its .ori and .addpar files. When cal_ori.img_ori names a file, that file is read and this one is ignored (with a warning if they differ)."),
    "Cali_2_Image": ("ptv.img_cal", "Calibration of camera 2 for parameter sets without cal_ori.img_ori: the base name of its .ori and .addpar files. When cal_ori.img_ori names a file, that file is read and this one is ignored (with a warning if they differ)."),
    "Cali_3_Image": ("ptv.img_cal", "Calibration of camera 3 for parameter sets without cal_ori.img_ori: the base name of its .ori and .addpar files. When cal_ori.img_ori names a file, that file is read and this one is ignored (with a warning if they differ)."),
    "Cali_4_Image": ("ptv.img_cal", "Calibration of camera 4 for parameter sets without cal_ori.img_ori: the base name of its .ori and .addpar files. When cal_ori.img_ori names a file, that file is read and this one is ignored (with a warning if they differ)."),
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
    "Median_Background": ("masking.median_background", "Remove the scene that does not move (walls, wires, "
                          "reflections): per pixel, the median of 60 frames spread through the whole recording is "
                          "subtracted before detection, and the high-pass is skipped. Built automatically into "
                          "background/, also for a short test run (the recording needs at least 20 frames)."),
    "Subtr_Mask": ("masking.mask_flag", "Subtract a fixed background image from every frame before detection "
                   "(walls, reflections that never move)."),
    "Base_Name_Mask": ("masking.mask_base_name", "The background images, with %d for the camera number 1..n "
                       "(# for 0..n-1 in older parameter sets), relative to the YAML folder "
                       "(e.g. img/background_%d.tif)."),
    "HighPass": ("ptv.hp_flag", "Remove slow brightness changes (uneven light) before detection. On for most "
                 "images; off if the background is already black."),
    "Negative": ("ptv.negative", "The particles are dark on a bright background: invert the images first."),
    "HighPass_Size": ("ptv.highpass_size", "Side [px] of the box whose mean is subtracted by the high-pass "
                      "filter. A few times the particle diameter: smaller removes the particles' own light, larger "
                      "leaves uneven background. Default 25."),
    # Sequence
    "Result_Store": ("output.store", "The Zarr store holding this run's results, relative to the YAML's folder. "
                     "Give each parameter set its own, or runs overwrite each other. Default res/run.zarr."),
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
    "Candidate_Limit": ("criteria.candidate_limit", "How many candidates along the epipolar line are kept per "
                        "dot and camera pair, the best first. Default 200; 0 keeps all (slower, more memory). Raise "
                        "it only for very dense images."),
    "Shared_Pass": ("ptv.shared_pass", "Second matching pass for particles that overlap in an image (one blob "
                    "holds two). More points and longer tracks when 'Suggest from my data' (Tracking parameters) "
                    "reports 10 % shared blobs or more; nothing changes on clean data. +10-30 % matching time."),
    "Light_Check": ("ptv.light_check", "Drop points seen by all cameras but one when the missing camera shows no "
                    "light there (a ghost). Goes with the shared-blob pass; removes 8-10 % of the points on real "
                    "recordings, some of them real."),
}


CAL_TIPS: dict[str, tuple[str, str]] = {
    # Images Data
    "cam_1": ("cal_ori.img_cal_name", "Image of the calibration target seen by camera 1 (e.g. cal/cam1.tif). "
              "Detection finds the target's dots in it."),
    **{f"cam_{n}": ("cal_ori.img_cal_name", f"Image of the calibration target seen by camera {n}.")
       for n in (2, 3, 4)},
    "ori_cam_1": ("cal_ori.img_ori", "The calibration result of camera 1 (e.g. cal/cam1.tif.ori): the camera's "
                  "position and angles. The lens and sensor terms go to the .addpar file of the same name. "
                  "The orientation buttons overwrite both and keep a .bck copy. Processing reads this file."),
    **{f"ori_cam_{n}": ("cal_ori.img_ori", f"The calibration result of camera {n} (.ori, with its .addpar).")
       for n in (2, 3, 4)},
    "fixp_name": ("cal_ori.fixp_name", "The calibration target's known points: one line per dot, 'id x y z' in "
                  "mm. The ids are the numbers P1-P4 refer to (Manual pre-orientation)."),
    "_cal_splitter": ("cal_ori.cal_splitter", "One sensor records all four views (an image splitter): the "
                      "calibration image of camera 1 is cut into four views, in the view order of Main "
                      "parameters. Separate from the splitter switch of Main parameters; turn on both for a "
                      "splitter rig. Also in the calibration window."),
    # Calibration Data Detection
    "h_image_size": ("ptv.imx", "Image width [px]. Shared with the whole run."),
    "v_image_size": ("ptv.imy", "Image height [px]. Shared with the whole run."),
    "h_pixel_size": ("ptv.pix_x", "Pixel width on the sensor [mm] (e.g. 0.01 for 10 um pixels). From the "
                     "camera's data sheet, times the binning. Shared with the whole run."),
    "v_pixel_size": ("ptv.pix_y", "Pixel height on the sensor [mm]. Shared with the whole run."),
    "grey_value_treshold_1": ("detect_plate.gvth_1", "Grey threshold for the target's dots in camera 1: "
                              "pixels brighter than this can belong to a dot. Separate from the particle "
                              "thresholds (Main parameters). Check with Detection in the calibration window."),
    "grey_value_treshold_2": ("detect_plate.gvth_2", "Grey threshold for the target's dots in camera 2."),
    "grey_value_treshold_3": ("detect_plate.gvth_3", "Grey threshold for the target's dots in camera 3."),
    "grey_value_treshold_4": ("detect_plate.gvth_4", "Grey threshold for the target's dots in camera 4."),
    "min_npix": ("detect_plate.min_npix", "Smallest dot, in pixels: smaller blobs are noise and dropped."),
    "min_npix_x": ("detect_plate.min_npix_x", "Smallest width of a dot [px]."),
    "min_npix_y": ("detect_plate.min_npix_y", "Smallest height of a dot [px]."),
    "max_npix": ("detect_plate.max_npix", "Largest dot, in pixels: larger blobs (reflections, the target's "
                 "edge, labels) are dropped."),
    "max_npix_x": ("detect_plate.max_npix_x", "Largest width of a dot [px]."),
    "max_npix_y": ("detect_plate.max_npix_y", "Largest height of a dot [px]."),
    "tolerable_discontinuity": ("detect_plate.tol_dis", "How much the brightness may rise again inside one blob "
                                "before it is split into two dots. Dots on a target are well apart, so a "
                                "large value is fine."),
    "sum_of_grey": ("detect_plate.sum_grey", "Smallest total brightness of a dot (sum of its grey values): "
                    "drops faint specks."),
    "size_of_crosses": ("detect_plate.size_cross", "Size of the crosses that mark detected dots [px]."),
    "sortgrid_radius": ("sortgrid.radius", "Calibration only (particle images have their own settings). How far "
                        "[px] a detected dot of the target may be from the projected position of its known point "
                        "to be matched to it. About 3 times the error of the current camera guess, and below "
                        "half the distance between neighbouring dots (Sortgrid prints it per camera): 8-10 px "
                        "for a converged calibration on the test targets, about 15 while the first guess is "
                        "rough. Too large: a known point whose dot was missed takes a neighbour ('used twice'). "
                        "Too small: points near the edges are dropped. 0 or missing: 10."),
    # Manual pre-orientation: filled in below
    # Calibration Orientation Param.
    "Examine_Flag": ("examine.Examine_Flag", "Multi-plane calibration, step 1: a flat target recorded at "
                     "several known depths. With this on, Fine tuning also writes the matched points of the "
                     "current plane (.crd: image, .fix: known 3D) next to the .ori file (cal/cam1.tif.crd ...). "
                     "Copy them to each plane's name (multi_planes.plane_name + camera number, e.g. "
                     "cal/plane1_cam1.tif.crd) for step 2."),
    "Combine_Flag": ("examine.Combine_Flag", "Multi-plane calibration, step 2: Fine tuning fits all the planes "
                     "listed in the multi_planes section of the YAML together, as one 3D target, from the "
                     ".crd/.fix files of step 1. The .ori names must contain cam1, cam2, ..."),
    "plane_names": ("multi_planes.plane_name", "Multi-plane calibration: the file name of each plane without "
                    "the camera number, comma separated (cal/plane1_cam, cal/plane2_cam). Each needs "
                    "<name><camera>.tif.fix and .tif.crd. multi_planes.n_planes is the number of names."),
    "cc": ("orient.cc", "Fit the focal length (camera constant). Needs a target that spans depth (a 3D target "
           "or several planes): from one flat plane the focal length trades off with the distance to it. "
           "Usually fitted together with xh and yh."),
    "xh": ("orient.xh", "Fit the principal point in x (where the optical axis meets the sensor). With cc and yh."),
    "yh": ("orient.yh", "Fit the principal point in y. With cc and xh."),
    "k1": ("orient.k1", "Fit radial lens distortion, first term. The next step after cc, xh, yh when the "
           "residuals grow towards the image edges. Needs dots near the edges; from a single flat plane it "
           "can bend the edges wrongly."),
    "k2": ("orient.k2", "Fit radial lens distortion, second term. Together with k1."),
    "k3": ("orient.k3", "Fit radial lens distortion, third term. Only for strong distortion (wide-angle "
           "lenses) and many dots across the image."),
    "p1": ("orient.p1", "Fit decentering distortion (lens not centred on the sensor). Last, with k3, only if "
           "the residuals keep a pattern."),
    "p2": ("orient.p2", "Fit decentering distortion, second term. With p1."),
    "scale": ("orient.scale", "Fit a horizontal pixel scale. For old analog cameras and frame grabbers; keep "
              "off for digital cameras (square pixels)."),
    "shear": ("orient.shear", "Fit a shear of the sensor axes. For old analog cameras; keep off for digital "
              "cameras."),
    "interf": ("orient.interf", "Fit the tilt of the window between camera and fluid. Try it last, when a "
               "camera looks through a flat window or a splitter that may be tilted and its residuals stay "
               "high: on a real splitter rig it took one camera from 2.4 to 1.1 px."),
    # Dumbbell
    "dumbbell_eps": ("dumbbell.dumbbell_eps", "Orientation from dumbbell: frames whose reconstructed dumbbell "
                     "length differs from the true length by more than this [mm] are dropped. 0 keeps all."),
    "dumbbell_scale": ("dumbbell.dumbbell_scale", "Orientation from dumbbell: the true distance between the "
                       "two balls [mm]. It sets the scale of the calibration; must be above 0."),
    "dumbbell_penalty_weight": ("dumbbell.dumbbell_penalty_weight", "Orientation from dumbbell: how much a "
                                "wrong dumbbell length counts against the image residuals. Larger keeps the "
                                "scale closer to the true length; 0 ignores the length (no scale)."),
    "dumbbell_step": ("dumbbell.dumbbell_step", "Use every n-th frame. Used by the standalone dumbbell tool "
                      "only; the calibration window uses every frame of the sequence range."),
    "dumbbell_fixed_camera": ("dumbbell.dumbbell_fixed_camera", "Orientation from dumbbell: the camera that "
                              "stays as it is, the reference for the others. 0 = the camera that saw both "
                              "balls in the most frames."),
    # Shaking
    "shaking_first_frame": ("shaking.shaking_first_frame", "First frame of the particles used by Tracer "
                            "self-cal and Orientation with particles (after a sequence and tracking run)."),
    "shaking_last_frame": ("shaking.shaking_last_frame", "Last frame of the particles used by Tracer self-cal "
                           "and Orientation with particles."),
    "shaking_max_num_points": ("shaking.shaking_max_num_points", "Tracer self-cal: at most this many reliable "
                               "particles in the fit (0 = 400)."),
    "shaking_max_num_frames": ("shaking.shaking_max_num_frames", "Tracer self-cal: at most this many frames, "
                               "spread evenly over the range (20-50 keeps it fast on long recordings)."),
    "shaking_tol_px": ("shaking.shaking_tol_px", "Tracer self-cal: how close [px] a particle's projection must "
                       "come to a detection to count as seen by that camera."),
    "shaking_hold_cam": ("shaking.shaking_hold_cam", "Tracer self-cal: the camera that stays as it is. 0 = the "
                         "camera with the fewest ghost points. The other cameras move to agree with it."),
}

for _n in range(1, 5):
    for _k in range(1, 5):
        CAL_TIPS[f"img_{_n}_p{_k}"] = (
            "man_ori.nr",
            f"Camera {_n}: the id (from the target's point file) of the dot you click as point {_k} in Manual "
            "orient. Pick four dots far apart, not on one line, visible in every camera. "
            "Orient. with file and Raw orientation compute the first camera position from them.",
        )

#: Labels for the reference page where the dialog's own label needs its group to make sense.
REF_LABELS: dict[str, str] = {
    **{f"grey_value_treshold_{n}": f"Grey threshold, camera {n}" for n in range(1, 5)},
    **{f"img_{n}_p{k}": f"Camera {n}, P{k}" for n in range(1, 5) for k in range(1, 5)},
    "_cal_splitter": "Split calibration image into 4?",
}


def tip(name: str, width: int = 70, tips: dict[str, tuple[str, str]] | None = None) -> str:
    """The hover text for a dialog field, wrapped (Qt does not wrap plain tooltips)."""
    key, text = (MAIN_TIPS if tips is None else tips)[name]
    return textwrap.fill(f"{text} [YAML: {key}]", width)


def cal_tip(name: str) -> str:
    """The hover text for a Calibration parameters field."""
    return tip(name, tips=CAL_TIPS)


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
                             "Size_Cross", "Median_Background", "Subtr_Mask", "Base_Name_Mask", "HighPass", "HighPass_Size",
                             "Negative"),
    "Sequence": ("Seq_First", "Seq_Last", "Basename_1_Seq", "Basename_2_Seq", "Basename_3_Seq", "Basename_4_Seq",
                 "Parallel_Preprocess", "Num_Workers", "Result_Store"),
    "Observation Volume": ("Xmin", "Xmax", "Zmin1", "Zmin2", "Zmax1", "Zmax2"),
    "Criteria for correspondences": ("Min_Corr_nx", "Min_Corr_ny", "Min_Corr_npix", "Sum_gv", "Min_Weight_corr",
                                     "Tol_Band", "Candidate_Limit", "Shared_Pass", "Light_Check"),
}


#: The fields of each Calibration parameters tab, in the dialog's order.
CAL_TABS: dict[str, tuple[str, ...]] = {
    "Images Data": ("cam_1", "cam_2", "cam_3", "cam_4", "ori_cam_1", "ori_cam_2", "ori_cam_3", "ori_cam_4",
                    "fixp_name", "_cal_splitter"),
    "Calibration Data Detection": ("h_image_size", "v_image_size", "h_pixel_size", "v_pixel_size",
                                   "grey_value_treshold_1", "grey_value_treshold_2", "grey_value_treshold_3",
                                   "grey_value_treshold_4", "min_npix", "min_npix_x", "min_npix_y", "max_npix",
                                   "max_npix_x", "max_npix_y", "tolerable_discontinuity", "sum_of_grey",
                                   "size_of_crosses", "sortgrid_radius"),
    "Manual pre-orientation": tuple(f"img_{n}_p{k}" for n in range(1, 5) for k in range(1, 5)),
    "Calibration Orientation Param.": ("Examine_Flag", "Combine_Flag", "plane_names", "cc", "xh",
                                       "yh", "k1", "k2", "k3", "p1", "p2", "scale", "shear", "interf"),
    "Dumbbell calibration parameters": ("dumbbell_eps", "dumbbell_scale",
                                        "dumbbell_penalty_weight", "dumbbell_step",
                                        "dumbbell_fixed_camera"),
    "Shaking calibration parameters": ("shaking_first_frame", "shaking_last_frame", "shaking_max_num_points",
                                       "shaking_max_num_frames", "shaking_tol_px", "shaking_hold_cam"),
}
