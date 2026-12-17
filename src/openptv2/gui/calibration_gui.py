"""
Copyright (c) 2008-2013, Tel Aviv University
Copyright (c) 2013 - the OpenPTV team
The software is distributed under the terms of MIT-like license
http://opensource.org/licenses/MIT
"""

import os
import re
import shutil
from pathlib import Path
from typing import Union

import numpy as np
from chaco.api import (
    ArrayPlotData,
    Plot,
    gray,
)
from chaco.tools.better_zoom import BetterZoom as SimpleZoom
from chaco.tools.image_inspector_tool import ImageInspectorTool
from enable.component_editor import ComponentEditor
from imageio.v3 import imread
from skimage.color import rgb2gray
from skimage.util import img_as_ubyte
from traits.api import Bool, Button, HasTraits, Instance, Int, Str
from traitsui.api import HGroup, Item, ListEditor, VGroup, View

from openptv2.calibration import Calibration
from openptv2.calibration_diagnostics import check_sortgrid
from openptv2.config.parameter_models import default, sortgrid_radius
from openptv2.image_scaling import to_uint8
from openptv2.imgcoord import image_coordinates
from openptv2.orientation import (
    external_calibration,
    full_calibration,
    match_detection_to_ref,
)
from openptv2.tracking_framebuf import TargetArray
from openptv2.transforms import convert_arr_metric_to_pixel

from . import ptv
from .code_editor import addparEditor, oriEditor
from .experiment import Experiment
from .text_box_overlay import TextBoxOverlay

# recognized names for the flags:
NAMES = ["cc", "xh", "yh", "k1", "k2", "k3", "p1", "p2", "scale", "shear", "interf"]
SCALE = 5000  # legacy fixed magnification; fallback only (see ARROW_TARGET_PX)
ARROW_TARGET_PX = 25  # adaptive: scale residual arrows so the median is ~this long
LEFT_PANEL_ITEM_WIDTH = -200


# -------------------------------------------
class ClickerTool(ImageInspectorTool):
    left_changed = Int(1)
    right_changed = Int(1)
    x = 0
    y = 0

    def __init__(self, *args, **kwargs):
        super(ClickerTool, self).__init__(*args, **kwargs)

    def normal_left_down(self, event):
        if self.component is not None:
            self.x, self.y = self.component.map_index((event.x, event.y))
            self.left_changed = 1 - self.left_changed
            self.last_mouse_position = (event.x, event.y)

    def normal_right_down(self, event):
        if self.component is not None:
            self.x, self.y = self.component.map_index((event.x, event.y))
            self.right_changed = 1 - self.right_changed
            self.last_mouse_position = (event.x, event.y)


# -------------------------------------------------------------


class PlotWindow(HasTraits):
    _plot = Instance(Plot)
    _click_tool = Instance(ClickerTool)
    _right_click_avail = 0
    name = Str
    view = View(
        Item(name="_plot", editor=ComponentEditor(), show_label=False),
    )

    def __init__(self):
        super().__init__()
        padd = 25
        self._plot_data = ArrayPlotData()
        self._x, self._y = [], []
        self.man_ori = [1, 2, 3, 4]
        self._plot = Plot(self._plot_data, default_origin="top left")
        self._plot.padding_left = padd
        self._plot.padding_right = padd
        self._plot.padding_top = padd
        self._plot.padding_bottom = padd

    def left_clicked_event(self):
        """left click event"""
        print("left clicked")
        if len(self._x) < 4:
            self._x.append(self._click_tool.x)
            self._y.append(self._click_tool.y)
        print(self._x, self._y)

        self.drawcross("coord_x", "coord_y", self._x, self._y, "red", 5)

        if self._plot.overlays is not None:
            self._plot.overlays.clear()
        self.plot_num_overlay(self._x, self._y, self.man_ori)

    def right_clicked_event(self):
        """right click event"""
        print("right clicked")
        if len(self._x) > 0:
            self._x.pop()
            self._y.pop()
            print(self._x, self._y)

            self.drawcross("coord_x", "coord_y", self._x, self._y, "red", 5)
            if self._plot.overlays is not None:
                self._plot.overlays.clear()
            self.plot_num_overlay(self._x, self._y, self.man_ori)
        else:
            if self._right_click_avail:
                print("deleting point by right mouse button is not implemented")
                # self.py_rclick_delete(
                #     self._click_tool.x, self._click_tool.y, self.cameraN
                # )
                #
                #
                # x = []
                # y = []
                # self.py_get_pix_N(x, y, self.cameraN)
                # self.drawcross("x", "y", x[0], y[0], "blue", 4)

    def attach_tools(self):
        """Attaches the necessary tools to the plot"""
        self._click_tool = ClickerTool(self._img_plot)
        self._click_tool.on_trait_change(self.left_clicked_event, "left_changed")
        self._click_tool.on_trait_change(self.right_clicked_event, "right_changed")
        self._img_plot.tools.append(self._click_tool)
        self._zoom_tool = SimpleZoom(
            component=self._plot, tool_mode="box", always_on=False
        )
        self._zoom_tool.max_zoom_out_factor = 1.0
        self._img_plot.tools.append(self._zoom_tool)
        if self._plot.index_mapper is not None:
            self._plot.index_mapper.on_trait_change(
                self.handle_mapper, "updated", remove=False
            )
        if self._plot.value_mapper is not None:
            self._plot.value_mapper.on_trait_change(
                self.handle_mapper, "updated", remove=False
            )

    def drawcross(self, str_x, str_y, x, y, color1="blue", mrk_size=1, marker="plus"):
        """
        Draws crosses on images
        """
        self._plot_data.set_data(str_x, x)
        self._plot_data.set_data(str_y, y)
        self._plot.plot(
            (str_x, str_y),
            type="scatter",
            color=color1,
            marker=marker,
            marker_size=mrk_size,
        )
        self._plot.request_redraw()

    def drawline(self, str_x, str_y, x1, y1, x2, y2, color1):
        self._plot_data.set_data(str_x, [x1, x2])
        self._plot_data.set_data(str_y, [y1, y2])
        self._plot.plot((str_x, str_y), type="line", color=color1)
        self._plot.request_redraw()

    def drawquiver(self, x1c, y1c, x2c, y2c, color, linewidth=1.0, scale=1.0):
        x1, y1, x2, y2 = self.remove_short_lines(x1c, y1c, x2c, y2c, min_length=0)
        if len(x1) > 0:
            vectors = np.array(
                (
                    (np.array(x2) - np.array(x1)) / scale,
                    (np.array(y2) - np.array(y1)) / scale,
                )
            ).T
            self._plot_data.set_data("index", x1)
            self._plot_data.set_data("value", y1)
            self._plot_data.set_data("vectors", vectors)
            self._plot.quiverplot(
                ("index", "value", "vectors"), arrow_size=0, line_color="red"
            )

    def remove_short_lines(self, x1, y1, x2, y2, min_length=2):
        x1f, y1f, x2f, y2f = [], [], [], []
        for x1_val, y1_val, x2_val, y2_val in zip(x1, y1, x2, y2):
            if abs(x1_val - x2_val) > min_length or abs(y1_val - y2_val) > min_length:
                x1f.append(x1_val)
                y1f.append(y1_val)
                x2f.append(x2_val)
                y2f.append(y2_val)
        return x1f, y1f, x2f, y2f

    def handle_mapper(self):
        for i in range(0, len(self._plot.overlays)):
            if hasattr(self._plot.overlays[i], "real_position"):
                coord_x1, coord_y1 = self._plot.map_screen(
                    [self._plot.overlays[i].real_position]
                )[0]
                self._plot.overlays[i].alternate_position = (
                    coord_x1,
                    coord_y1,
                )

    def plot_num_overlay(self, x, y, txt, text_color="white", border_color="red"):
        for i, (x_val, y_val, txt_val) in enumerate(zip(x, y, txt)):
            coord_x, coord_y = self._plot.map_screen([(x_val, y_val)])[0]
            ovlay = TextBoxOverlay(
                component=self._plot,
                text=str(txt_val),
                alternate_position=(coord_x, coord_y),
                real_position=(x_val, y_val),
                text_color=text_color,
                border_color=border_color,
            )
            self._plot.overlays.append(ovlay)

    def update_image(self, image, is_float=False):
        """Push an image to the Chaco plot.

        The non-float branch used to be ``image.astype(np.uint8)``, an unsafe
        cast that WRAPS for anything wider than 8 bits: a 16-bit frame with
        values 2112..65520 displays as 64..240 with the bright parts folded
        round to dark, which reads as a broken camera rather than a broken
        conversion.  ``to_uint8`` applies the same fixed full-range mapping the
        loaders and the detectors use, so what you see is what the algorithm
        sees.
        """
        if is_float:
            self._plot_data.set_data("imagedata", np.asarray(image, dtype=np.float32))
        else:
            self._plot_data.set_data("imagedata", to_uint8(image, "fixed"))

        self._img_plt = self._plot.img_plot("imagedata", colormap=gray)[0]
        self._plot.request_redraw()


class CalibrationGUI(HasTraits):
    status_text = Str("")
    ori_cam_name = []
    ori_cam = []
    num_cams = Int(0)
    pass_init = Bool(False)
    pass_sortgrid = Bool(False)
    pass_raw_orient = Bool(False)
    pass_init_disabled = Bool(False)
    button_edit_cal_parameters = Button()
    button_showimg = Button()
    button_detection = Button()
    button_manual = Button()
    button_file_orient = Button()
    button_init_guess = Button()
    button_sort_grid = Button()
    button_sort_grid_init = Button()
    exclude_ids_text = Str(" ")
    button_raw_orient = Button()
    button_fine_orient = Button()
    button_orient_part = Button()
    button_orient_dumbbell = Button()
    button_restore_orient = Button()
    button_suggest_eps0 = Button()
    button_tracer_selfcal = Button()
    button_checkpoint = Button()
    button_ap_figures = Button()
    button_edit_ori_files = Button()
    button_edit_addpar_files = Button()
    button_test = Button()
    _cal_splitter = Bool()

    def __init__(self, yaml_path: Union[Path | str]):
        super(CalibrationGUI, self).__init__()
        self.need_reset = 0
        self.yaml_path = Path(yaml_path).resolve()
        self.working_folder = (
            self.yaml_path.parent
        )  # Use the folder containing the YAML as working dir
        os.chdir(self.working_folder)
        print(f"Calibration GUI working directory: {Path.cwd()}")

        # Create Experiment using the YAML file
        from .parameter_manager import ParameterManager

        pm = ParameterManager()
        pm.from_yaml(self.yaml_path)
        self.experiment = Experiment(pm=pm)
        self.experiment.populate_runs(self.working_folder, active_yaml=self.yaml_path)

        ptv_params = self.experiment.get_parameter("ptv")
        if ptv_params is None:
            raise ValueError("Failed to load PTV parameters")
        self.num_cams = self.experiment.get_n_cam()

        # Seed the "Split into 4?" checkbox from the YAML so it reflects
        # actual state on load, rather than always starting unchecked while
        # cal_ori.cal_splitter: true silently forces splitting regardless of
        # what the checkbox shows or the user does with it (the two were
        # OR'd together, so once the YAML said true the checkbox could only
        # ever add splitting, never remove it).
        self._cal_splitter = bool(self.get_parameter("cal_ori").get("cal_splitter"))

        # Initialize detections to prevent AttributeError
        self.detections = None

        self.camera = [PlotWindow() for i in range(self.num_cams)]
        for i in range(self.num_cams):
            self.camera[i].name = f"Camera{i + 1}"
            self.camera[i].cameraN = i
            # self.camera[i].py_rclick_delete = ptv.py_rclick_delete
            # self.camera[i].py_get_pix_N = ptv.py_get_pix_N

    view = View(
        HGroup(
            VGroup(
                Item(
                    name="button_showimg",
                    label="Load images/parameters",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_detection",
                    label="Detection",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_manual",
                    label="Manual orient.",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_file_orient",
                    label="Orient. with file",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_init_guess",
                    label="Show initial guess",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_sort_grid",
                    label="Sortgrid",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_raw_orient",
                    label="Raw orientation",
                    show_label=False,
                    enabled_when="pass_sortgrid",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_fine_orient",
                    label="Fine tuning",
                    show_label=False,
                    enabled_when="pass_raw_orient",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_orient_dumbbell",
                    label="Orientation from dumbbell",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_restore_orient",
                    label="Restore ori files",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_suggest_eps0",
                    label="Suggest eps0",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_tracer_selfcal",
                    label="Tracer self-cal",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    label="Exclude IDs:",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="exclude_ids_text",
                    show_label=False,
                    tooltip="Exclude Ids: cam:id pairs to drop, e.g. '2:53,4:94'. "
                    "Re-run Sortgrid to apply.",
                    resizable=True,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_edit_cal_parameters",
                    label="Edit calibration parameters",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_edit_ori_files",
                    label="Edit ori files",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_edit_addpar_files",
                    label="Edit addpar files",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="_",
                    label="",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="button_orient_part",
                    label="Orientation with particles",
                    show_label=False,
                    enabled_when="pass_init",
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    label="Split into 4 views?",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                Item(
                    name="_cal_splitter",
                    show_label=False,
                    width=LEFT_PANEL_ITEM_WIDTH,
                ),
                springy=False,
            ),
            Item(
                "camera",
                style="custom",
                editor=ListEditor(
                    use_notebook=True,
                    deletable=False,
                    dock_style="tab",
                    page_name=".name",
                ),
                show_label=False,
                width=-1000,
                resizable=True,
            ),
            orientation="horizontal",
        ),
        title="Calibration",
        id="view1",
        width=1.0,
        height=1.0,
        resizable=True,
        statusbar="status_text",
    )

    def _button_edit_cal_parameters_fired(self):
        from .parameter_gui import Calib_Params

        # Create and show the calibration parameters GUI
        calib_params_gui = Calib_Params(experiment=self.experiment)
        calib_params_gui.edit_traits(view="Calib_Params_View", kind="livemodal")

        # The dialog writes cal_splitter into self.experiment.pm directly
        # (parameter_gui.py's Calib_Params save logic) but self._cal_splitter
        # was only ever seeded once, at __init__ -- without this, editing and
        # saving "Split calibration image into 4?" in that dialog leaves this
        # screen's own checkbox (and the runtime behavior at
        # _button_showimg_fired, which reads self._cal_splitter) silently
        # showing the old value until the whole GUI is reloaded from YAML.
        self._cal_splitter = bool(self.get_parameter("cal_ori").get("cal_splitter"))

    def _button_showimg_fired(self):

        print("Loading images/parameters \n")
        (
            self.cpar,
            self.spar,
            self.vpar,
            self.track_par,
            self.tpar,
            self.cals,
            self.epar,
        ) = ptv.py_start_proc_c(self.experiment.pm)

        self.epar = self.get_parameter("examine")
        ptv_params = self.experiment.pm.get_parameter("ptv")

        if self.epar["Combine_Flag"] is True:  # type: ignore
            print("Combine Flag is On")
            self.MultiParams = self.get_parameter("multi_planes")
            for i in range(self.MultiParams["n_planes"]):
                print(self.MultiParams["plane_name"][i])

            self.pass_raw_orient = True
            self.status_text = "Multiplane calibration."

        self.cal_images = []

        if self._cal_splitter:
            print("Using splitter in Calibration")
            imname = self.get_parameter("cal_ori")["img_cal_name"][0]
            if Path(imname).exists():
                print(f"Splitting calibration image: {imname}")
                temp_img = imread(imname)
                if temp_img.ndim > 2:
                    temp_img = rgb2gray(temp_img[:, :, :3])
                # Same view order as the sequence pipeline, so calibration
                # and processing cannot disagree on the view<->camera mapping.
                splitted_images = ptv.image_split(
                    temp_img, order=ptv_params.get("splitter_order")
                )
                for split_img in splitted_images:
                    self.cal_images.append(img_as_ubyte(split_img))
            else:
                print(f"Calibration image not found: {imname}")
                # Create zero images for each camera when calibration image not found
                for _ in range(len(self.camera)):
                    self.cal_images.append(
                        img_as_ubyte(
                            np.zeros(
                                (ptv_params["imy"], ptv_params["imx"]), dtype=np.uint8
                            )
                        )
                    )
        else:
            img_cal_names = self.get_parameter("cal_ori").get("img_cal_name", [])
            for i, cam in enumerate(self.camera):
                imname = img_cal_names[i] if i < len(img_cal_names) else ""
                if Path(imname).exists():
                    im = imread(imname)
                    if im.ndim > 2:
                        im = rgb2gray(im[:, :, :3])
                    self.cal_images.append(img_as_ubyte(im))
                else:
                    print(f"Calibration image not found: {imname}")
                    self.cal_images.append(
                        img_as_ubyte(
                            np.zeros(
                                (ptv_params["imy"], ptv_params["imx"]), dtype=np.uint8
                            )
                        )
                    )

        self.reset_show_images()

        man_ori_params = self.get_parameter("man_ori")
        for i in range(len(self.camera)):
            for j in range(4):
                self.camera[i].man_ori[j] = man_ori_params["nr"][i * 4 + j]

        self.pass_init = True
        self.status_text = "Initialization finished."

    def _button_detection_fired(self):
        if self.need_reset:
            self.reset_show_images()
            self.need_reset = False
        print(" Detection procedure \n")
        self.status_text = "Detection procedure"

        if self.cpar.get_hp_flag():
            for i, im in enumerate(self.cal_images):
                self.cal_images[i] = ptv.preprocess_image(im.copy(), 1, self.cpar, 25)

        self.reset_show_images()

        # Get parameter dictionaries for py_detection_proc_c
        ptv_params = self.get_parameter("ptv")
        target_params_dict = {"detect_plate": self.get_parameter("detect_plate")}

        self.detections, corrected = ptv.py_detection_proc_c(
            self.num_cams, self.cal_images, ptv_params, target_params_dict
        )

        x = [[i.pos()[0] for i in row] for row in self.detections]
        y = [[i.pos()[1] for i in row] for row in self.detections]

        self.drawcross("x", "y", x, y, "blue", 4)

        for i in range(self.num_cams):
            self.camera[i]._right_click_avail = 1

    def _button_manual_fired(self):
        """Manual orientation of cameras by clicking on 4 points"""

        print(
            "Start manual orientation, click 4 times in 4 cameras and then press this button again"
        )
        points_set = True
        short_cams = []
        for i in range(self.num_cams):
            if len(self.camera[i]._x) < 4:
                print(f"Camera {i} not enough points: {self.camera[i]._x}")
                points_set = False
                short_cams.append(i + 1)
            else:
                print(f"Camera {i} has 4 points: {self.camera[i]._x}")

        if not points_set:
            self.status_text = (
                f"NOT saved -- need 4 clicks in every camera; "
                f"cam{'s' if len(short_cams) > 1 else ''} "
                f"{', '.join(str(c) for c in short_cams)} "
                f"{'have' if len(short_cams) > 1 else 'has'} fewer than 4."
            )

        if points_set:
            # Save to YAML instead of man_ori.dat
            man_ori_coords = {}
            for i in range(self.num_cams):
                cam_key = f"camera_{i}"
                man_ori_coords[cam_key] = {}
                for j in range(4):
                    point_key = f"point_{j + 1}"
                    man_ori_coords[cam_key][point_key] = {
                        "x": float(self.camera[i]._x[j]),
                        "y": float(self.camera[i]._y[j]),
                    }

            # Update only the man_ori_coordinates section in YAML
            self.experiment.pm.parameters["man_ori_coordinates"] = man_ori_coords
            self._save_man_ori_coordinates()
            self.status_text = "Manual orientation coordinates saved to YAML."

    def _save_man_ori_coordinates(self):
        """
        Save only the man_ori_coordinates section to the YAML file, without touching other parameters.
        """
        import yaml

        yaml_path = getattr(self.experiment.pm, "yaml_path", None)
        if yaml_path is None:
            print("No YAML path found for saving man_ori_coordinates.")
            return
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f) or {}
        data["man_ori_coordinates"] = self.experiment.pm.parameters[
            "man_ori_coordinates"
        ]
        with open(yaml_path, "w") as f:
            yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
        print("Saved man_ori_coordinates", data["man_ori_coordinates"])

    def _button_file_orient_fired(self):
        if self.need_reset:
            self.reset_show_images()
            self.need_reset = 0

        # Load from YAML instead of man_ori.dat
        man_ori_coords = self.experiment.pm.parameters.get("man_ori_coordinates", {})

        if not man_ori_coords:
            self.status_text = (
                "No manual orientation coordinates found in YAML parameters."
            )
            return

        for i in range(self.num_cams):
            cam_key = f"camera_{i}"
            self.camera[i]._x = []
            self.camera[i]._y = []

            if cam_key in man_ori_coords:
                for j in range(4):
                    point_key = f"point_{j + 1}"
                    if point_key in man_ori_coords[cam_key]:
                        point_data = man_ori_coords[cam_key][point_key]
                        self.camera[i]._x.append(float(point_data["x"]))
                        self.camera[i]._y.append(float(point_data["y"]))
                    else:
                        # Default values if point not found
                        self.camera[i]._x.append(0.0)
                        self.camera[i]._y.append(0.0)
            else:
                # Default values if camera not found
                for j in range(4):
                    self.camera[i]._x.append(0.0)
                    self.camera[i]._y.append(0.0)

        self.status_text = "Manual orientation coordinates loaded from YAML."

        man_ori_params = self.get_parameter("man_ori")
        for i in range(self.num_cams):
            for j in range(4):
                self.camera[i].man_ori[j] = man_ori_params["nr"][i * 4 + j]
            self.status_text = "man_ori.par loaded."
            self.camera[i].left_clicked_event()

        self.status_text = "Loading orientation data from YAML finished."

    def _button_init_guess_fired(self):
        if self.need_reset:
            self.reset_show_images()
            self.need_reset = 0

        self.cal_points = self._read_cal_points()

        self.cals = []
        for i_cam in range(self.num_cams):
            cal = Calibration()
            tmp = self.get_parameter("cal_ori")["img_ori"][i_cam]
            cal.from_file(tmp, tmp.replace(".ori", ".addpar"))
            self.cals.append(cal)

        for i_cam in range(self.num_cams):
            self._project_cal_points(i_cam)

    def _project_cal_points(self, i_cam, color="orange"):
        x, y, pnr = [], [], []
        for row in self.cal_points:
            projected = image_coordinates(
                np.atleast_2d(row["pos"]),
                self.cals[i_cam],
                self.cpar.get_multimedia_params(),
            )
            pos = convert_arr_metric_to_pixel(projected, self.cpar)

            x.append(pos[0][0])
            y.append(pos[0][1])
            pnr.append(row["id"])

        self.drawcross("init_x", "init_y", x, y, color, 3, i_cam=i_cam)
        self.camera[i_cam].plot_num_overlay(x, y, pnr)

        self.status_text = "Initial guess finished."

    def _parse_exclude_ids(self) -> dict:
        """Parse the "Exclude IDs" text field: 'cam:id,cam:id,...' (1-indexed
        camera) -> {cam_index (0-indexed): {id, ...}}. Silently skips
        malformed entries rather than raising, since this runs on every
        Sortgrid click and a typo mid-edit shouldn't crash the GUI."""
        result: dict = {}
        entries = self.exclude_ids_text.replace("\n", ",").split(",")
        for pair in entries:
            pair = pair.strip()
            if not pair or ":" not in pair:
                continue
            cam_str, id_str = pair.split(":", 1)
            try:
                cam = int(cam_str.strip()) - 1
                pid = int(id_str.strip())
            except ValueError:
                continue
            result.setdefault(cam, set()).add(pid)
        return result

    def _button_sort_grid_fired(self):
        if self.need_reset:
            self.reset_show_images()
            self.need_reset = 0

        # Check if detections exist
        if self.detections is None:
            self.status_text = "Please run detection first"
            return

        self.cal_points = self._read_cal_points()
        self.sorted_targs = []
        exclude_by_cam = self._parse_exclude_ids()

        # Honor the configured sortgrid search radius (pixels). Without this
        # the match falls back to match_detection_to_ref's hardcoded eps=25,
        # which for a good initial guess is loose enough to snap a reference
        # point onto a neighbouring detection -- the "shifted dots" symptom.
        # 0/missing -> a tight default: better to drop a marginal match than
        # mislabel it (raw orientation refines from the confident ones).
        radius = sortgrid_radius(self.experiment.pm.parameters)

        print("_button_sort_grid_fired")
        print(f"Sortgrid search radius: {radius} px")
        if exclude_by_cam:
            print(f"Excluding IDs (cam-index: ids): {exclude_by_cam}")

        for i_cam in range(self.num_cams):
            targs = match_detection_to_ref(
                self.cals[i_cam],
                self.cal_points["pos"],
                self.detections[i_cam],
                self.cpar,
                eps=radius,
            )
            exclude_ids = exclude_by_cam.get(i_cam, set())
            x, y, pnr = [], [], []
            for t in targs:
                if t.pnr() == -999:
                    continue
                cal_id = self.cal_points["id"][t.pnr()]
                if cal_id in exclude_ids:
                    t.set_pnr(-999)
                    continue
                pnr.append(cal_id)
                x.append(t.pos()[0])
                y.append(t.pos()[1])

            self.sorted_targs.append(targs)
            self.camera[i_cam]._plot.overlays = []
            self.camera[i_cam].plot_num_overlay(x, y, pnr)

        checks = []
        for i_cam in range(self.num_cams):
            detected = [t.pos() for t in self.detections[i_cam]]
            matched = [t.pos() for t in self.sorted_targs[i_cam] if t.pnr() != -999]
            checks.append(check_sortgrid(np.array(detected), np.array(matched), radius))
        self.status_text = f"Sort grid finished (radius {radius} px): " + "; ".join(
            c.text(i + 1) for i, c in enumerate(checks))
        print(self.status_text)
        self.pass_sortgrid = True

    def _button_raw_orient_fired(self):
        if self.need_reset:
            self.reset_show_images()
            self.need_reset = 0

        self._backup_ori_files()

        for i_cam in range(self.num_cams):
            selected_points = np.zeros((4, 3))
            for i, cp_id in enumerate(self.cal_points["id"]):
                for j in range(4):
                    if cp_id == self.camera[i_cam].man_ori[j]:
                        selected_points[j, :] = self.cal_points["pos"][i, :]
                        continue

            manual_detection_points = np.array(
                (self.camera[i_cam]._x, self.camera[i_cam]._y)
            ).T

            success = external_calibration(
                self.cals[i_cam],
                selected_points,
                manual_detection_points,
                self.cpar,
            )

            if success is False:
                print("Initial guess has not been successful\n")
            else:
                self.camera[i_cam]._plot.overlays = []
                self._project_cal_points(i_cam, color="red")
                self._write_ori(i_cam)

        self.status_text = "Orientation finished"
        self.pass_raw_orient = True

    def _button_fine_orient_fired(self):
        if self.need_reset:
            self.reset_show_images()
            self.need_reset = 0

        self._backup_ori_files()

        orient_params = self.get_parameter("orient")
        flags = [name for name in NAMES if orient_params.get(name) == 1]

        for i_cam in range(self.num_cams):
            if self.epar.get("Combine_Flag", False):
                self.status_text = "Multiplane calibration."
                all_known = []
                all_detected = []

                for i in range(self.MultiParams["n_planes"]):
                    match = re.search(
                        r"cam[_-]?(\d)", self.get_parameter("cal_ori")["img_ori"][i_cam]
                    )
                    if match:
                        c = match.group(1)
                        print(
                            f"Camera number found: {c} in {self.get_parameter('cal_ori')['img_ori'][i_cam]}"
                        )
                    else:
                        raise ValueError(
                            "Camera number not found in {}".format(
                                self.get_parameter("cal_ori")["img_ori"][i_cam]
                            )
                        )

                    file_known = self.MultiParams["plane_name"][i] + c + ".tif.fix"
                    file_detected = self.MultiParams["plane_name"][i] + c + ".tif.crd"

                    try:
                        known = np.loadtxt(file_known)
                        detected = np.loadtxt(file_detected)
                    except BaseException:
                        raise IOError(
                            "reading {} or {} failed".format(file_known, file_detected)
                        )

                    if np.any(detected == -999):
                        raise ValueError(
                            (
                                "Using undetected points in {} will cause "
                                + "silliness. Quitting."
                            ).format(file_detected)
                        )

                    num_known = len(known)
                    num_detect = len(detected)

                    if num_known != num_detect:
                        raise ValueError(
                            f"Number of detected points {num_known} does not match"
                            " number of known points {num_detect} for \
                                {file_known}, {file_detected}"
                        )

                    if len(all_known) > 0:
                        detected[:, 0] = (
                            all_detected[-1][-1, 0] + 1 + np.arange(len(detected))
                        )

                    all_known.append(known)
                    all_detected.append(detected)

                all_known = np.vstack(all_known)[:, 1:]
                all_detected = np.vstack(all_detected)

                targs = TargetArray(len(all_detected))
                for tix, det in enumerate(all_detected):
                    targ = targs[tix]

                    targ.set_pnr(tix)
                    targ.set_pos(det[1:])

                self.cal_points = np.empty((all_known.shape[0],)).astype(
                    dtype=[("id", "i4"), ("pos", "3f8")]
                )
                self.cal_points["pos"] = all_known
            else:
                targs = self.sorted_targs[i_cam]

            try:
                print(f"Calibrating external (6DOF) and flags: {flags} \n")
                residuals, _used, _err_est = full_calibration(
                    self.cals[i_cam],
                    self.cal_points["pos"],
                    targs,
                    self.cpar,
                    flags,
                )
            except BaseException:
                print("Error in OPTV full_calibration, attempting Scipy")
                self._project_cal_points(i_cam)

                residuals = ptv.full_scipy_calibration(
                    self.cals[i_cam],
                    self.cal_points["pos"],
                    targs,
                    self.cpar,
                    flags=flags,
                )

            self._write_ori(i_cam, addpar_flag=True)

            # Draw a residual vector at each MATCHED calibration point only.
            # Iterate by index so targs[i] and residuals[i] stay aligned, and
            # skip unmatched reference points: full_calibration marks them with
            # pnr == -999 and a NaN residual (their placeholder position is the
            # image origin, which previously produced spurious lines from 0,0).
            # Note: targ_ix values run 0..n-1 and never equal -999, so the old
            # `if t != -999` filter never fired and let placeholders through.
            x, y, resx, resy = [], [], [], []
            for i in range(len(targs)):
                pnr = targs[i].pnr() if callable(targs[i].pnr) else targs[i].pnr
                if pnr == -999:
                    continue
                if i >= len(residuals) or np.isnan(residuals[i, 0]):
                    continue
                pos = targs[i].pos()
                x.append(pos[0])
                y.append(pos[1])
                resx.append(residuals[i, 0])
                resy.append(residuals[i, 1])

            # ADAPTIVE arrow magnification. The fixed SCALE=5000 turned a good
            # sub-pixel fit into 40-100px arrows that read as "way off"; instead
            # scale so the MEDIAN residual arrow is ~ARROW_TARGET_PX long,
            # regardless of the residual's units -- direction/relative-length
            # (the actual diagnostic) is preserved, alarm removed.
            mag = np.hypot(resx, resy) if x else np.array([])
            med = float(np.median(mag[np.isfinite(mag)])) if len(mag) else 0.0
            arrow_scale = (ARROW_TARGET_PX / med) if med > 0 else SCALE
            u = [px + arrow_scale * rx for px, rx in zip(x, resx)]
            v = [py + arrow_scale * ry for py, ry in zip(y, resy)]

            self.camera[i_cam]._plot.overlays.clear()
            self.drawcross("orient_x", "orient_y", x, y, "orange", 5, i_cam=i_cam)
            self.camera[i_cam].drawquiver(x, y, u, v, "red")
            # Honest, unamplified view of the fit: detected vs reprojected DOTS,
            # plus a saved color-by-magnitude residual-field PNG per camera.
            self._plot_reprojection_dots(i_cam, targs)

        self.status_text = "Orientation finished."

    def _plot_reprojection_dots(self, i_cam, targs):
        """Overlay detected (green circles) vs reprojected (red dots) for the
        matched calibration points -- the true, unamplified picture of the fit.
        targs[i] corresponds to self.cal_points['pos'][i] (sortgrid aligns them),
        so unmatched points (pnr == -999) are skipped."""
        mm = self.cpar.get_multimedia_params()
        dx, dy, rx, ry = [], [], [], []
        for i in range(len(targs)):
            pnr = targs[i].pnr() if callable(targs[i].pnr) else targs[i].pnr
            if pnr == -999:
                continue
            pos = targs[i].pos()
            dx.append(pos[0])
            dy.append(pos[1])
            proj = image_coordinates(
                np.atleast_2d(self.cal_points["pos"][i]), self.cals[i_cam], mm
            )
            px = convert_arr_metric_to_pixel(proj, self.cpar)
            rx.append(px[0][0])
            ry.append(px[0][1])
        self.camera[i_cam].drawcross(
            "reproj_det_x", "reproj_det_y", dx, dy, "green", 8, marker="circle"
        )
        self.camera[i_cam].drawcross(
            "reproj_rep_x", "reproj_rep_y", rx, ry, "red", 4, marker="dot"
        )
        self._save_residual_field(i_cam, dx, dy, rx, ry)

    def _save_residual_field(self, i_cam, dx, dy, rx, ry):
        """Save the color-by-magnitude residual VECTOR FIELD PNG (the spatial
        pattern that reveals aberrations vs outliers) to
        cal/calib_matches/camN_residual_field.png. Best-effort: a plotting
        failure must not abort the calibration."""
        if not dx:
            return
        try:
            from openptv2.calibration_diagnostics import save_residual_field_figure

            det = np.column_stack([dx, dy])
            rep = np.column_stack([rx, ry])
            err = np.hypot(det[:, 0] - rep[:, 0], det[:, 1] - rep[:, 1])
            img = self.cal_images[i_cam] if i_cam < len(self.cal_images) else None
            ori = self.get_parameter("cal_ori")["img_ori"][i_cam]
            outdir = Path(ori).resolve().parent / "calib_matches"
            outdir.mkdir(parents=True, exist_ok=True)
            dest = outdir / f"cam{i_cam + 1}_residual_field.png"
            rms = float(np.sqrt(np.mean(err**2)))
            save_residual_field_figure(
                det,
                rep,
                err,
                img,
                dest,
                scale=15.0,
                title=f"cam{i_cam + 1}  residual vector field  (n={len(det)}, "
                f"RMS={rms:.2f}px)",
            )
            self.status_text = f"Residual field saved: {dest}"
        except Exception as exc:  # noqa: BLE001 - diagnostics must never break calib
            print(f"residual-field save skipped for cam{i_cam + 1}: {exc}")

    def _residuals_k(self, x, cal, XYZ, xy, cpar):
        cal.set_radial_distortion(x)
        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return np.sum(residuals**2)

    def _residuals_p(self, x, cal, XYZ, xy, cpar):
        cal.set_decentering(x)
        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return np.sum(residuals**2)

    def _residuals_s(self, x, cal, XYZ, xy, cpar):
        cal.set_affine_trans(x)
        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return np.sum(residuals**2)

    def _residuals_combined(self, x, cal, XYZ, xy, cpar):
        cal.set_radial_distortion(x[:3])
        cal.set_decentering(x[3:5])
        cal.set_affine_trans(x[5:])

        targets = convert_arr_metric_to_pixel(
            image_coordinates(XYZ, cal, cpar.get_multimedia_params()), cpar
        )
        xyt = np.array([t.pos() if t.pnr() != -999 else [np.nan, np.nan] for t in xy])
        residuals = np.nan_to_num(xyt - targets)
        return residuals

    def _write_ori(self, i_cam, addpar_flag=False):
        tmp = np.array(
            [
                self.cals[i_cam].get_pos(),
                self.cals[i_cam].get_angles(),
                self.cals[i_cam].get_affine(),
                self.cals[i_cam].get_decentering(),
                self.cals[i_cam].get_radial_distortion(),
            ],
            dtype=object,
        )

        if np.any(np.isnan(np.hstack(tmp))):
            raise ValueError(
                f"Calibration parameters for camera {i_cam} contain NaNs. Aborting write operation."
            )

        # cal_ori.img_ori: the file processing reads too (pipeline.calibration.calibration_files)
        from openptv2.pipeline.calibration import _addpar_for

        ori = self.get_parameter("cal_ori")["img_ori"][i_cam]
        if addpar_flag:
            addpar = _addpar_for(ori)
        else:
            addpar = "tmp.addpar"

        print("Saving:", ori, addpar)
        self.cals[i_cam].write(ori.encode(), addpar.encode())
        if self.epar.get("Examine_Flag", False) and not self.epar.get(
            "Combine_Flag", False
        ):
            self.save_point_sets(i_cam)

    def save_point_sets(self, i_cam):
        ori = self.get_parameter("cal_ori")["img_ori"][i_cam]
        txt_detected = ori.replace("ori", "crd")
        txt_matched = ori.replace("ori", "fix")

        detected, known = [], []
        targs = self.sorted_targs[i_cam]
        for i, t in enumerate(targs):
            if t.pnr() != -999:
                detected.append(t.pos())
                known.append(self.cal_points["pos"][i])
        nums = np.arange(len(detected))

        detected = np.hstack((nums[:, None], np.array(detected)))
        known = np.hstack((nums[:, None], np.array(known)))

        np.savetxt(txt_detected, detected, fmt="%9.5f")
        np.savetxt(txt_matched, known, fmt="%10.5f")

    def _button_orient_part_fired(self):
        """Orientation using a particle tracking method."""
        self._backup_ori_files()
        targs_all, targ_ix_all, residuals_all = ptv.py_calibration(10, self)

        shaking_params = self.get_parameter("shaking")
        seq_first = shaking_params["shaking_first_frame"]
        seq_last = shaking_params["shaking_last_frame"]

        base_names = [self.spar.get_img_base_name(i) for i in range(self.num_cams)]

        for i_cam in range(self.num_cams):
            targ_ix = targ_ix_all[i_cam]
            targs = targs_all[i_cam]
            residuals = residuals_all[i_cam]

            x, y = zip(*[targs[t].pos() for t in targ_ix if t != -999])
            x, y = zip(*[(xi, yi) for xi, yi in zip(x, y) if xi != 0 and yi != 0])

            self.camera[i_cam]._plot.overlays.clear()

            if os.path.exists(base_names[i_cam] % seq_first):
                for i_seq in range(seq_first, seq_last + 1):
                    temp_img = []
                    for seq in range(seq_first, seq_last):
                        _ = imread(base_names[i_cam] % seq)
                        temp_img.append(img_as_ubyte(_))

                    temp_img = np.array(temp_img)
                    temp_img = np.max(temp_img, axis=0)

                self.camera[i_cam].update_image(temp_img)

            self.drawcross("orient_x", "orient_y", x, y, "orange", 5, i_cam=i_cam)

            self.camera[i_cam].drawquiver(
                x,
                y,
                x + 5 * residuals[: len(x), 0],
                y + 5 * residuals[: len(x), 1],
                "red",
            )

        self.status_text = "Orientation with particles finished."

    def _button_orient_dumbbell_fired(self):
        """Orientation using a dumbbell calibration method."""
        self._backup_ori_files()
        ptv.py_calibration(12, self)

        self.status_text = "Orientation with dumbbell finished."

    def _button_restore_orient_fired(self):
        """Restores original orientation files from backup."""
        print("Restoring ORI files\n")
        self.restore_ori_files()

    def _button_suggest_eps0_fired(self):
        """Sweep the epipolar band on the current calibration and report the
        eps0 that maximizes correct 4-camera quadruplets with no spurious ones.
        Ground truth is the calblock: a quadruplet is correct only if all four
        dots share one calblock ID (see autocalibration.suggest_eps0)."""
        from openptv2.autocalibration import suggest_eps0

        self.status_text = "Sweeping epipolar band (eps0)..."
        try:
            sug = suggest_eps0(self.working_folder, self.cpar, self.cals)
        except Exception as exc:  # noqa: BLE001 - a suggestion must never crash the GUI
            self.status_text = f"eps0 suggestion failed: {exc}"
            print(f"eps0 suggestion failed: {exc}")
            return
        if not sug or sug.get("recommended") is None:
            self.status_text = (
                "eps0 suggestion: n/a (needs 4 cameras, a "
                "criteria: block, and detected cal targets)"
            )
            return
        msg = (
            f"Suggested eps0 = {sug['recommended']:.3f} "
            f"({sug['max_correct']} correct quadruplets, 0 spurious; "
            f"current {sug['current']:.3f}). Set criteria.eps0 in the YAML."
        )
        self.status_text = msg
        print(msg)
        print(f"{'eps0':>7} {'quads':>6} {'correct':>8} {'wrong':>6}")
        for row in sug["sweep"]:
            print(
                f"{row['eps0']:>7.4f} {row['quads']:>6} "
                f"{row['correct']:>8} {row['wrong']:>6}"
            )

    def _button_tracer_selfcal_fired(self):
        """Joint self-calibration on real tracer particles from the Zarr RunStore:
        diagnoses which camera causes the most ghosts, filters out ghost
        candidates, couples the cameras via high-confidence real 3D particles,
        and re-triangulates the RunStore when RCM improves."""
        from openptv2.autocalibration import (
            retriangulate_store,
            tracer_self_calibrate,
        )

        # Shaking parameters (optional block) drive the tracer self-calibration.
        try:
            shk = self.get_parameter("shaking")
        except KeyError:
            shk = {}
        first = shk.get("shaking_first_frame")
        last = shk.get("shaking_last_frame")
        frames = None
        if first is not None and last is not None and last >= first:
            frames = list(range(int(first), int(last) + 1))
            max_frames = shk.get("shaking_max_num_frames")
            if max_frames and len(frames) > int(max_frames):
                idx = np.linspace(0, len(frames) - 1, int(max_frames)).astype(int)
                frames = [frames[i] for i in idx]
        max_particles = int(shk.get("shaking_max_num_points") or default("shaking", "shaking_max_num_points"))
        tol_px = float(shk.get("shaking_tol_px") or default("shaking", "shaking_tol_px"))
        # 0 in the dialog selects "auto" (cleanest camera); 1..N is 1-indexed
        raw_hold = int(shk.get("shaking_hold_cam", 0) or 0)
        hold_cam: int | str = "auto" if raw_hold <= 0 else (raw_hold - 1)

        self.status_text = "Tracer self-calibration (this may take a moment)..."
        print("Tracer self-cal: button clicked, starting...", flush=True)
        try:
            new_cals, info = tracer_self_calibrate(
                self.working_folder,
                self.cpar,
                self.cals,
                frames=frames,
                max_particles=max_particles,
                tol_px=tol_px,
                hold_cam=hold_cam,
                iters=3,
            )
        except Exception as exc:  # noqa: BLE001 - must never crash the GUI
            self.status_text = f"tracer self-cal failed: {exc}"
            print(f"tracer self-cal failed: {exc}")
            return
        if "skipped" in info:
            self.status_text = (
                f"tracer self-cal: n/a ({info['skipped']}). "
                "Run the sequence + tracking first."
            )
            return
        before, after = info["rcm_before"] * 1000, info["rcm_after"] * 1000
        sep0 = info.get("separation_ratio_before")
        sep1 = info.get("separation_ratio_after")
        sep_txt = (
            f", ghost/real sep {sep0:.2f}x -> {sep1:.2f}x"
            if sep0 is not None and sep1 is not None
            else ""
        )
        msg = (
            f"Tracer self-cal: RCM {before:.1f} -> {after:.1f} um"
            f"{sep_txt} ({info['n_particles']} real particles, "
            f"cam{info['hold_cam'] + 1} held, worst=cam{info.get('worst_cam', 0) + 1})"
        )
        print(msg)
        if after < before:
            self._backup_ori_files()
            self.cals = new_cals
            for cam in range(self.num_cams):
                if cam != info["hold_cam"]:
                    self._write_ori(cam, addpar_flag=True)
            try:
                retri = retriangulate_store(
                    self.working_folder, new_cals, self.cpar
                )
                print(
                    f"[tracer self-cal] updated Zarr RunStore correspondences: "
                    f"{retri['n_points']} points across {retri['n_frames']} frames",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[tracer self-cal] note: retriangulate_store skipped ({exc})")
            self.status_text = (
                msg + " -- refined .ori + RunStore updated (backups *.bck)."
            )
        else:
            self.status_text = msg + " -- no improvement; cals unchanged."

    def reset_plots(self):
        """Resets all plots in the camera windows."""
        for cam in self.camera:
            cam._plot.delplot(*cam._plot.plots.keys()[0:])
            cam._plot.overlays.clear()

    def reset_show_images(self):
        """Resets the images in all camera windows."""
        for i, cam in enumerate(self.camera):
            cam._plot.delplot(*list(cam._plot.plots.keys())[0:])
            cam._plot.overlays = []
            cam._plot_data.set_data("imagedata", to_uint8(self.cal_images[i], "fixed"))

            cam._img_plot = cam._plot.img_plot("imagedata", colormap=gray)[0]
            cam._x = []
            cam._y = []
            cam._img_plot.tools = []

            cam.attach_tools()
            cam._plot.request_redraw()

    def _button_edit_ori_files_fired(self):
        """Opens the editor for orientation files."""
        editor = oriEditor(experiment=self.experiment)
        editor.edit_traits(kind="livemodal")

    def _button_edit_addpar_files_fired(self):
        """Opens the editor for additional parameter files."""
        editor = addparEditor(experiment=self.experiment)
        editor.edit_traits(kind="livemodal")

    def drawcross(self, str_x, str_y, x, y, color1, size1, i_cam=None):
        """Draws crosses on the camera plots."""
        if i_cam is None:
            for i in range(self.num_cams):
                self.camera[i].drawcross(str_x, str_y, x[i], y[i], color1, size1)
        else:
            self.camera[i_cam].drawcross(str_x, str_y, x, y, color1, size1)

    def _backup_ori_files(self):
        for f in self.get_parameter("cal_ori")["img_ori"][: self.num_cams]:
            print(f"Backing up {f}")
            shutil.copyfile(f, f + ".bck")
            g = f.replace("ori", "addpar")
            shutil.copyfile(g, g + ".bck")

    def restore_ori_files(self):
        for f in self.get_parameter("cal_ori")["img_ori"][: self.num_cams]:
            print(f"Restoring {f}")
            shutil.copyfile(f + ".bck", f)
            g = f.replace("ori", "addpar")
            shutil.copyfile(g + ".bck", g)

    def _read_cal_points(self):
        return np.atleast_1d(
            np.loadtxt(
                str(self.get_parameter("cal_ori")["fixp_name"]),
                dtype=[("id", "i4"), ("pos", "3f8")],
                skiprows=0,
            )
        )

    def get_parameter(self, key):
        """Helper method to get parameters from experiment safely"""
        params = self.experiment.get_parameter(key)
        if params is None:
            raise KeyError(f"Parameter '{key}' not found.")
        return params


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python calibration_gui.py <parameters_yaml_file>")
        sys.exit(1)

    active_param_path = Path(sys.argv[1]).resolve()
    if not active_param_path.exists():
        print(f"Error: Parameter folder '{active_param_path}' does not exist.")
        sys.exit(1)

    print(f"Using active path: {active_param_path}")

    calib_gui = CalibrationGUI(active_param_path)
    calib_gui.configure_traits()
