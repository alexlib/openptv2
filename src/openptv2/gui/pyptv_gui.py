# ruff: noqa: E402
import copy
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

from openptv2.image_scaling import to_uint8

# chaco.overlays.data_label has an ASCII-art docstring with backslashes in a
# non-raw string -- a SyntaxWarning at compile time (Python 3.12+), from
# chaco's own vendored code, not ours. Nothing to fix on our side; silencing
# it here (scoped to chaco, before chaco.api is imported below) keeps our
# own SyntaxWarnings visible instead of hiding them behind a blanket filter.
warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"chaco\..*")

from chaco.api import ArrayDataSource, ArrayPlotData, LinearMapper, Plot, gray
from chaco.tools.api import PanTool, ZoomTool
from chaco.tools.image_inspector_tool import ImageInspectorTool
from enable.component_editor import ComponentEditor
from skimage.color import rgb2gray
from skimage.io import imread
from skimage.util import img_as_ubyte
from traits.api import Bool, Enum, File, HasTraits, Instance, Int, List, Str
from traitsui.api import (
    FileEditor,
    Handler,
    HGroup,
    Item,
    ListEditor,
    Separator,
    TreeEditor,
    TreeNode,
    VGroup,
    View,
    VSplit,
)
from traitsui.menu import Action, Menu, MenuBar

from openptv2 import __version__ as openptv_version
from openptv2.epipolar import epipolar_curve
from openptv2.roi_mask import apply_roi_mask

from . import ptv
from .calibration_gui import CalibrationGUI
from .detection_gui import DetectionGUI
from .experiment import Experiment, Paramset
from .mask_gui import MaskGUI
from .parameter_gui import Calib_Params, Main_Params, Tracking_Params
from .parameter_manager import ParameterManager
from .quiverplot import QuiverPlot
from .tracking_viz_panel import create_tracking_viz_panel

"""PyPTV_GUI is the GUI for the OpenPTV (www.openptv.net) written in
Python with Traits, TraitsUI, Numpy, Scipy and Chaco

Copyright (c) 2008-2023, Turbulence Structure Laboratory, Tel Aviv University
Distributed under the terms of the MIT license, see LICENSE.

"""


class FilteredFileBrowserExample(HasTraits):
    """
    An example showing how to filter for specific file types.
    """

    file_path = File()

    view = View(
        Item(
            "file_path",
            label="Select a YAML File",
            editor=FileEditor(filter=["*.yaml", "*.yml"]),
        ),
        title="YAML File Browser",
        buttons=["OK", "Cancel"],
        resizable=True,
    )


class Clicker(ImageInspectorTool):
    """
    Clicker class handles right mouse click actions from the tree
    and menubar actions
    """

    left_changed = Int(0)
    right_changed = Int(0)
    x, y = 0, 0

    def __init__(self, *args, **kwargs):
        super(Clicker, self).__init__(*args, **kwargs)

    def normal_left_down(self, event):
        """Handles the left mouse button being clicked.
        Fires the **new_value** event with the data (if any) from the event's
        position.
        """
        plot = self.component
        if plot is not None:
            self.x, self.y = plot.map_index((event.x, event.y))
            self.data_value = plot.value.data[self.y, self.x]
            self.last_mouse_position = (event.x, event.y)
            self.left_changed = 1 - self.left_changed
            # print(f"left: x={self.x}, y={self.y}, I={self.data_value}, {self.left_changed}")

    def normal_right_down(self, event):
        plot = self.component
        if plot is not None:
            self.x, self.y = plot.map_index((event.x, event.y))
            self.last_mouse_position = (event.x, event.y)
            self.data_value = plot.value.data[self.y, self.x]
            #  print(f"normal right down: x={self.x}, y={self.y}, I={self.data_value}")
            self.right_changed = 1 - self.right_changed

    # def normal_mouse_move(self, event):
    #     pass


# --------------------------------------------------------------
class CameraWindow(HasTraits):
    """CameraWindow class contains the relevant information and functions for
    a single camera window: image, zoom, pan important members:
    _plot_data  - contains image data to display (used by update_image)
    _plot - instance of Plot class to use with _plot_data
    _click_tool - instance of Clicker tool for the single camera window,
    to handle mouse processing
    """

    _plot = Instance(Plot)
    # _click_tool = Instance(Clicker)
    rclicked = Int(0)

    cam_color = ""
    name = ""
    view = View(Item(name="_plot", editor=ComponentEditor(), show_label=False))

    def __init__(self, color, name):
        """
        Initialization of plot system
        """
        super(HasTraits, self).__init__()
        padd = 25
        self._plot_data = ArrayPlotData()  # we need set_data
        self._plot = Plot(self._plot_data, default_origin="top left")
        self._plot.padding_left = padd
        self._plot.padding_right = padd
        self._plot.padding_top = padd
        self._plot.padding_bottom = padd
        (
            self.right_p_x0,
            self.right_p_y0,
            self.right_p_x1,
            self.right_p_y1,
            self._quiverplots,
        ) = ([], [], [], [], [])
        self.cam_color = color
        self.name = name

    def attach_tools(self):
        """attach_tools(self) contains the relevant tools:
        clicker, pan, zoom"""

        print(f" Attaching clicker to camera {self.name}")
        self._click_tool = Clicker(component=self._img_plot)
        self._click_tool.on_trait_change(self.left_clicked_event, "left_changed")
        self._click_tool.on_trait_change(self.right_clicked_event, "right_changed")
        # self._img_plot.tools.clear()
        self._img_plot.tools.append(self._click_tool)

        pan = PanTool(self._plot, drag_button="middle")
        zoom_tool = ZoomTool(self._plot, tool_mode="box", always_on=False)
        # zoom_tool.max_zoom_out_factor = 1.0  # Disable "bird view" zoom out
        self._img_plot.overlays.append(zoom_tool)
        self._img_plot.tools.append(pan)
        # print(self._img_plot.tools)

    def left_clicked_event(
        self,
    ):  # TODO: why do we need the ClickerTool if we can handle mouse
        # clicks here?
        """left_clicked_event - processes left click mouse
        events and displays coordinate and grey value information
        on the screen
        """
        print(
            f"left click in {self.name} x={self._click_tool.x} pix,y={self._click_tool.y} pix,I={self._click_tool.data_value}"
        )

    def right_clicked_event(self):
        """right mouse button click event flag"""
        # # self._click_tool.right_changed = 1
        print(
            f"right click in {self.name}, x={self._click_tool.x},y={self._click_tool.y}, I={self._click_tool.data_value}, {self.rclicked}"
        )
        self.rclicked = 1

    def create_image(self, image, is_float=False):
        """create_image - displays/updates image in the current camera window
        parameters:
            image - image data
            is_float - if true, displays an image as float array,
            else displays as byte array (B&W or gray)
        example usage:
            create_image(image,is_float=False)
        """
        # print('image shape = ', image.shape, 'is_float =', is_float)
        # if image.ndim > 2:
        #     image = img_as_ubyte(rgb2gray(image))
        #     is_float = False

        if is_float:
            self._plot_data.set_data("imagedata", np.asarray(image, dtype=np.float32))
        else:
            self._plot_data.set_data("imagedata", to_uint8(image, "fixed"))

        # if not hasattr(
        #         self,
        #         "img_plot"):  # make a new plot if there is nothing to update
        #     self.img_plot = Instance(ImagePlot)

        self._img_plot = self._plot.img_plot("imagedata", colormap=gray)[0]
        self.attach_tools()

    def update_image(self, image, is_float=False):
        """update_image - displays/updates image in the current camera window
        parameters:
            image - image data
            is_float - if true, displays an image as float array,
            else displays as byte array (B&W or gray)
        example usage:
            update_image(image,is_float=False)
        """

        if is_float:
            self._plot_data.set_data("imagedata", image.astype(np.float32))
        else:
            self._plot_data.set_data("imagedata", image)

        # Seems that update data is already updating the content

        # self._plot.img_plot("imagedata", colormap=gray)[0]
        # self._plot.img_plot("imagedata", colormap=gray)
        self._plot.request_redraw()

    def drawcross(self, str_x, str_y, x, y, color, mrk_size, marker="plus"):
        """drawcross draws crosses at a given location (x,y) using color
        and marker in the current camera window parameters:
            str_x - label for x coordinates
            str_y - label for y coordinates
            x - array of x coordinates
            y - array of y coordinates
            mrk_size - marker size
            marker - type of marker, e.g "plus","circle"
        example usage:
            drawcross("coord_x","coord_y",[100,200,300],[100,200,300],2)
            draws plus markers of size 2 at points
                (100,100),(200,200),(200,300)
            :rtype:
        """
        self._plot_data.set_data(str_x, np.atleast_1d(x))
        self._plot_data.set_data(str_y, np.atleast_1d(y))
        self._plot.plot(
            (str_x, str_y),
            type="scatter",
            color=color,
            marker=marker,
            marker_size=mrk_size,
        )
        self._plot.request_redraw()

    def drawquiver(self, x1c, y1c, x2c, y2c, color, linewidth=1.0):
        """Draws multiple lines at once on the screen x1,y1->x2,y2 in the
        current camera window
        parameters:
            x1c - array of x1 coordinates
            y1c - array of y1 coordinates
            x2c - array of x2 coordinates
            y2c - array of y2 coordinates
            color - color of the line
            linewidth - linewidth of the line
        example usage:
            drawquiver ([100,200],[100,100],[400,400],[300,200],\
                'red',linewidth=2.0)
            draws 2 red lines with thickness = 2 :  \
                100,100->400,300 and 200,100->400,200

        """
        x1, y1, x2, y2 = self.remove_short_lines(x1c, y1c, x2c, y2c)
        if len(x1) > 0:
            xs = ArrayDataSource(x1)
            ys = ArrayDataSource(y1)

            quiverplot = QuiverPlot(
                index=xs,
                value=ys,
                index_mapper=LinearMapper(range=self._plot.index_mapper.range),
                value_mapper=LinearMapper(range=self._plot.value_mapper.range),
                origin=self._plot.origin,
                arrow_size=0,
                line_color=color,
                line_width=linewidth,
                ep_index=np.array(x2),
                ep_value=np.array(y2),
            )
            # Seems to be incorrect use of .add
            # self._plot.add(quiverplot)
            self._plot.overlays.append(quiverplot)

            # we need this to track how many quiverplots are in the current
            # plot
            self._quiverplots.append(quiverplot)

    @staticmethod
    def remove_short_lines(x1, y1, x2, y2):
        """removes short lines from the array of lines
        parameters:
            x1,y1,x2,y2 - start and end coordinates of the lines
        returns:
            x1f,y1f,x2f,y2f - start and end coordinates of the lines,
            with short lines removed example usage:
            x1,y1,x2,y2 = remove_short_lines( \
                [100,200,300],[100,200,300],[100,200,300],[102,210,320])
            3 input lines, 1 short line will be removed (100,100->100,102)
            returned coordinates:
            x1=[200,300]; y1=[200,300]; x2=[200,300]; y2=[210,320]
        """
        dx, dy = 2, 2  # minimum allowable dx,dy
        x1f, y1f, x2f, y2f = [], [], [], []
        for x1_val, y1_val, x2_val, y2_val in zip(x1, y1, x2, y2):
            if abs(x1_val - x2_val) > dx or abs(y1_val - y2_val) > dy:
                x1f.append(x1_val)
                y1f.append(y1_val)
                x2f.append(x2_val)
                y2f.append(y2_val)
        return x1f, y1f, x2f, y2f

    @staticmethod
    def _clip_line_to_rect(x1, y1, x2, y2, width, height):
        """Clip a line segment to image bounds using Liang-Barsky."""
        if width <= 0 or height <= 0:
            return None

        dx = x2 - x1
        dy = y2 - y1
        p = [-dx, dx, -dy, dy]
        q = [x1, (width - 1) - x1, y1, (height - 1) - y1]

        u1 = 0.0
        u2 = 1.0
        for pi, qi in zip(p, q):
            if pi == 0:
                if qi < 0:
                    return None
            else:
                t = qi / pi
                if pi < 0:
                    u1 = max(u1, t)
                else:
                    u2 = min(u2, t)
                if u1 > u2:
                    return None

        nx1 = x1 + u1 * dx
        ny1 = y1 + u1 * dy
        nx2 = x1 + u2 * dx
        ny2 = y1 + u2 * dy
        return nx1, ny1, nx2, ny2

    def drawline(self, str_x, str_y, x1, y1, x2, y2, color1, band_px=0.0):
        """drawline draws 1 line on the screen by using lineplot x1,y1->x2,y2
        parameters:
            str_x - label of x coordinate
            str_y - label of y coordinate
            x1,y1,x2,y2 - start and end coordinates of the line
            color1 - color of the line
            band_px - half-width of a tolerance band to draw either side, in
                PIXELS. Pass eps0/pix_x to show the epipolar band the matcher
                actually searches.
        example usage:
            drawline("x_coord","y_coord",100,100,200,200,red)
            draws a red line 100,100->200,200
        """
        imagedata = self._plot_data.get_data("imagedata")
        if imagedata is not None:
            height, width = imagedata.shape[:2]
            clipped = self._clip_line_to_rect(x1, y1, x2, y2, width, height)
            if clipped is None:
                return
            x1, y1, x2, y2 = clipped

        self._plot_data.set_data(str_x, [x1, x2])
        self._plot_data.set_data(str_y, [y1, y2])
        self._plot.plot((str_x, str_y), type="line", color=color1)

        # The band is the point of this: eps0 is a flat MILLIMETRE tolerance, so
        # at a 5 um pixel an eps0 of 0.5 is a +-100 PIXEL corridor.  Drawing only
        # the centre line makes the search look far tighter than it is, and a
        # calibration then gets blamed for what is a band-width setting.
        if band_px and band_px > 0.5:
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy))
            if length < 1e-9:
                return
            nx, ny = -dy / length * band_px, dx / length * band_px
            for sign, tag in ((1.0, "_hi"), (-1.0, "_lo")):
                self._plot_data.set_data(str_x + tag, [x1 + sign * nx, x2 + sign * nx])
                self._plot_data.set_data(str_y + tag, [y1 + sign * ny, y2 + sign * ny])
                self._plot.plot(
                    (str_x + tag, str_y + tag),
                    type="line",
                    color=color1,
                    line_style="dash",
                    line_width=1,
                )


def _eps0_band_px(vpar, cpar):
    """eps0 in PIXELS, for drawing the band the matcher searches.

    ``vpar.eps0`` is a flat millimetre tolerance on the sensor plane, so the
    conversion is a division by the pixel pitch -- and it is usually a much
    bigger number than people expect.
    """
    try:
        pix = 0.5 * (float(cpar.pix_x) + float(cpar.pix_y))
        return float(vpar.eps0) / pix if pix > 0 else 0.0
    except Exception:
        return 0.0


# ------------------------------------------
# Message Window System for capturing print statements
# ------------------------------------------


def _plugin_error_message(kind: str, name: str, exc: Exception) -> str:
    """Turn a plugin failure into an actionable dialog message."""
    if isinstance(exc, ImportError) and "rembg" in str(exc):
        return (
            f"{name!r} requires the optional 'rembg' package.\n"
            f"Install with: pip install openptv2[rembg]"
        )
    return f"{kind.capitalize()} plugin {name!r} failed:\n{exc}"


class TreeMenuHandler(Handler):
    """TreeMenuHandler handles the menu actions and tree node actions"""

    def _open_param_dialog(self, editor, object, dialog_cls, view_name, label):
        experiment = editor.get_parent(object)
        paramset = object

        # For a non-active run: swap experiment.pm with a fresh local pm loaded
        # from that run's YAML.  The active pm is preserved as an object reference
        # and restored in finally — no from_yaml call needed on the way back.
        original_pm = experiment.pm
        original_override = getattr(experiment, "_override_save_path", None)
        switched = False

        try:
            if isinstance(paramset, Paramset) and paramset != experiment.active_params:
                local_pm = ParameterManager()
                local_pm.from_yaml(paramset.yaml_path)
                experiment.pm = local_pm
                experiment._override_save_path = paramset.yaml_path
                switched = True

            print(label)
            dialog = dialog_cls(experiment=experiment)
            if dialog is None:
                raise RuntimeError("Failed to create parameters GUI (dialog is None)")

            run_label = f" [{paramset.name}]" if isinstance(paramset, Paramset) else ""
            view = copy.copy(dialog.trait_view(view_name))
            view.title = view.title + run_label
            return dialog.edit_traits(view=view, kind="livemodal")

        except Exception:
            import traceback

            print(f"\nERROR opening parameters dialog for '{paramset.name}':")
            traceback.print_exc()
            print(f"YAML path: {getattr(paramset, 'yaml_path', 'unknown')}")
            return None
        finally:
            # Restore unconditionally — object swap, no I/O needed.
            if switched:
                experiment.pm = original_pm
                experiment._override_save_path = original_override

    def configure_main_par(self, editor, object):
        result = self._open_param_dialog(
            editor,
            object,
            Main_Params,
            "Main_Params_View",
            "Configure main parameters via ParameterManager",
        )

        if result:
            print("Main parameters updated and saved to YAML")
        else:
            print("Main parameters dialog cancelled")

    def configure_cal_par(self, editor, object):
        result = self._open_param_dialog(
            editor,
            object,
            Calib_Params,
            "Calib_Params_View",
            "Configure calibration parameters via ParameterManager",
        )

        if result:
            print("Calibration parameters updated and saved to YAML")
        else:
            print("Calibration parameters dialog cancelled")

    def configure_track_par(self, editor, object):
        result = self._open_param_dialog(
            editor,
            object,
            Tracking_Params,
            "Tracking_Params_View",
            "Configure tracking parameters via ParameterManager",
        )

        if result:
            print("Tracking parameters updated and saved to YAML")
        else:
            print("Tracking parameters dialog cancelled")

    def set_active(self, editor, object):
        """sets a set of parameters as active"""
        experiment = editor.get_parent(object)
        paramset = object
        experiment.set_active(paramset)

        # Invalidate parameter cache since we switched parameter sets
        # The main GUI will need to get a reference to invalidate its cache
        # This could be done through the experiment or by adding a callback

    def copy_set_params(self, editor, object):
        experiment = editor.get_parent(object)
        paramset = object
        print("Copying set of parameters")
        print(f"paramset is {paramset.name}")

        # Find the next available run number above the largest one
        parent_dir = paramset.yaml_path.parent
        existing_yamls = list(parent_dir.glob("parameters_*.yaml"))
        numbers = [
            int(yaml_file.stem.split("_")[-1])
            for yaml_file in existing_yamls
            if yaml_file.stem.split("_")[-1].isdigit()
        ]
        next_num = max(numbers, default=0) + 1
        new_name = f"{paramset.name}_{next_num}"
        new_yaml_path = parent_dir / f"parameters_{new_name}.yaml"

        print(f"New parameter set: {new_name}, {new_yaml_path}")

        # Copy YAML file
        import shutil

        shutil.copy(paramset.yaml_path, new_yaml_path)
        print(f"Copied {paramset.yaml_path} to {new_yaml_path}")

        experiment.addParamset(new_name, new_yaml_path)

    def rename_set_params(self, editor, object):
        """rename_set_params renames the parameter set and its YAML file"""
        paramset = object
        experiment = editor.get_parent(object)
        print(f"Renaming parameter set: {paramset.name}")

        new_name = None
        # Attempt PySide6 QInputDialog first if Qt is running
        try:
            from PySide6.QtWidgets import QInputDialog

            text, ok = QInputDialog.getText(
                None, "Rename Parameter Set", "Enter new run name:", text=paramset.name
            )
            if ok and text.strip():
                new_name = text.strip()
        except Exception:
            pass

        # Fallback to TraitsUI modal dialog
        if new_name is None:
            dlg = RenameRunDialog(new_name=paramset.name)
            if dlg.configure_traits():
                new_name = dlg.new_name.strip()

        if new_name and new_name != paramset.name:
            try:
                experiment.rename_paramset(paramset.name, new_name)
                # Force TraitsUI tree view update
                experiment.trait_set(paramsets=list(experiment.paramsets))
                print(f"Successfully renamed parameter set to '{new_name}'")
            except Exception as e:
                print(f"Error renaming parameter set: {e}")

    def delete_set_params(self, editor, object):
        """delete_set_params deletes the node and the YAML file of parameters"""
        experiment = editor.get_parent(object)
        paramset = object
        print(f"Deleting parameter set: {paramset.name}")

        # Use the experiment's delete method which handles YAML files and validation
        try:
            experiment.delete_paramset(paramset)

            # The tree view should automatically update when the paramsets list changes
            # Force a trait change event to ensure the GUI updates
            experiment.trait_set(paramsets=experiment.paramsets)

            print(f"Successfully deleted parameter set: {paramset.name}")
        except ValueError as e:
            # Handle case where we try to delete the active parameter set
            print(f"Cannot delete parameter set: {e}")
        except Exception as e:
            print(f"Error deleting parameter set: {e}")

    # ------------------------------------------
    # Menubar actions
    # ------------------------------------------
    def new_action(self, info):
        print("not implemented")

    def open_action(self, info):

        filtered_browser_instance = FilteredFileBrowserExample()
        filtered_browser_instance.configure_traits()
        if filtered_browser_instance.file_path:
            print(
                f"\nYou selected the YAML file: {filtered_browser_instance.file_path}"
            )
            yaml_path = Path(filtered_browser_instance.file_path)
            if yaml_path.is_file() and yaml_path.suffix in {".yaml", ".yml"}:
                print(f"Initializing MainGUI with selected YAML: {yaml_path}")
                os.chdir(yaml_path.parent)  # Change to the directory of the YAML file
                main_gui = MainGUI(yaml_path)
                main_gui.configure_traits()
            else:
                print("\nNo file was selected.")

    def exit_action(self, info):
        print("not implemented")

    def saveas_action(self, info):
        print("not implemented")

    def init(self, info):
        """Called automatically when the GUI window opens to load and display the active images."""
        try:
            self.init_action(info)
        except Exception as e:
            print(f"Warning: Auto-init on startup failed: {e}")
        return True

    def init_action(self, info):
        """init_action - initializes the system using ParameterManager"""
        mainGui = info.object

        mainGui.ensure_res_directory_ready()

        if mainGui.exp1.active_params is None:
            print("Warning: No active parameter set found, setting to default.")
            mainGui.exp1.set_active(0)

        ptv_params = mainGui.get_parameter("ptv")

        if ptv_params.get("splitter", False):
            print("Using Splitter mode")
            imname = ptv_params["img_name"][0]
            if Path(imname).exists():
                temp_img = imread(imname)
                if temp_img.ndim > 2:
                    temp_img = rgb2gray(temp_img[:, :, :3])
                splitted_images = ptv.image_split(
                    temp_img, order=ptv_params.get("splitter_order")
                )
                for i, split_img in enumerate(splitted_images):
                    mainGui.orig_images[i] = img_as_ubyte(split_img)
        else:
            for i, imname in enumerate(ptv_params["img_name"]):
                resolved_name = ptv._frame_image_name(imname, 0)
                if resolved_name.exists():
                    print(f"Reading image {resolved_name}")
                    im = imread(resolved_name)
                    if im.ndim > 2:
                        im = rgb2gray(im)
                else:
                    print(f"Image {imname} does not exist, setting zero image")
                    h_img = ptv_params["imx"]
                    v_img = ptv_params["imy"]
                    im = np.zeros((v_img, h_img), dtype=np.uint8)

                mainGui.orig_images[i] = img_as_ubyte(im)

        # Reload YAML and Cython
        (
            mainGui.cpar,
            mainGui.spar,
            mainGui.vpar,
            mainGui.track_par,
            mainGui.tpar,
            mainGui.cals,
            mainGui.epar,
        ) = ptv.py_start_proc_c(mainGui.exp1.pm)

        # Centralized: get target_filenames from ParameterManager
        mainGui.target_filenames = mainGui.exp1.pm.get_target_filenames()

        mainGui.clear_plots()
        print("Init action")
        mainGui.create_plots(mainGui.orig_images, is_float=False)

        # Initialize Cython parameter objects on demand when needed for processing
        # The parameter data is now managed centrally by ParameterManager
        # Individual functions can call py_start_proc_c when they need C objects

        mainGui.pass_init = True
        print("Read all the parameters and calibrations successfully")

    def draw_mask_action(self, info):
        """drawing masks GUI"""
        print("Opening drawing mask GUI")
        info.object.pass_init = False
        print("Active parameters set")
        print(info.object.exp1.active_params.yaml_path)
        mask_gui = MaskGUI(info.object.exp1)
        mask_gui.configure_traits()

    def draw_trajectory_roi_action(self, info):
        """Draw the 3D trajectory ROI (XY/XZ/YZ inclusion polygons)."""
        from openptv2.gui.trajectory_roi_gui import draw_trajectory_roi
        from openptv2.storage import RunStoreError

        working_folder = Path(info.object.exp1.active_params.yaml_path).parent
        try:
            draw_trajectory_roi(working_folder)
        except FileNotFoundError as exc:
            print(f"Could not draw trajectory ROI: {exc}")
        except RunStoreError as exc:
            print(
                "Could not draw trajectory ROI: no sealed trajectories yet "
                f"({exc}). Run sequence + tracking for this experiment first "
                "-- the ROI is drawn against triangulated 3D positions, which "
                "only exist once tracking has produced trajectories."
            )

    def highpass_action(self, info):
        """highpass_action - calls ptv.py_pre_processing_c()"""
        mainGui = info.object
        ptv_params = mainGui.get_parameter("ptv")

        # Check invert setting
        if ptv_params.get("negative", False):
            print("Negative image")
            for i, im in enumerate(mainGui.orig_images):
                mainGui.orig_images[i] = ptv.negative(im)

        # Check mask flag
        # masking_params = mainGui.get_parameter('masking')
        masking_params = mainGui.get_parameter("masking") or {}
        if masking_params.get("mask_flag", False):
            print("Subtracting mask")
            try:
                for i, im in enumerate(mainGui.orig_images):
                    background_name = masking_params["mask_base_name"].replace(
                        "#", str(i)
                    )
                    print(f"Subtracting {background_name}")
                    background = imread(background_name)
                    mainGui.orig_images[i] = np.clip(
                        mainGui.orig_images[i] - background, 0, 255
                    ).astype(np.uint8)
            except ValueError as exc:
                raise ValueError("Failed subtracting mask") from exc

        mainGui.orig_images = [
            apply_roi_mask(im, i) for i, im in enumerate(mainGui.orig_images)
        ]

        print("highpass started")
        mainGui.orig_images = ptv.py_pre_processing_c(
            mainGui.num_cams, mainGui.orig_images, ptv_params
        )
        mainGui.update_plots(mainGui.orig_images)
        print("highpass finished")

    def img_coord_action(self, info):
        """img_coord_action - runs detection function"""
        mainGui = info.object

        ptv_params = mainGui.get_parameter("ptv")
        targ_rec_params = mainGui.get_parameter("targ_rec")

        # Format target_params correctly for _populate_tpar
        target_params = {"targ_rec": targ_rec_params}

        print("Start detection")
        (
            mainGui.detections,
            mainGui.corrected,
        ) = ptv.py_detection_proc_c(
            mainGui.num_cams,
            mainGui.orig_images,
            ptv_params,
            target_params,
        )
        print("Detection finished")
        x = [[i.pos()[0] for i in row] for row in mainGui.detections]
        y = [[i.pos()[1] for i in row] for row in mainGui.detections]
        mainGui.drawcross_in_all_cams("x", "y", x, y, "blue", 3)

    def _clean_correspondences(self, tmp):
        """Clean correspondences array"""
        x1, y1 = [], []
        for x in tmp:
            tmp = x[(x != -999).any(axis=1)]
            x1.append(tmp[:, 0])
            y1.append(tmp[:, 1])
        return x1, y1

    def corresp_action(self, info):
        """corresp_action calls ptv.py_correspondences_proc_c()"""
        mainGui = info.object

        print("correspondence proc started")
        (
            mainGui.sorted_pos,
            mainGui.sorted_corresp,
            mainGui.num_targs,
        ) = ptv.py_correspondences_proc_c(mainGui)

        names = ["pair", "tripl", "quad"]
        use_colors = ["yellow", "green", "red"]

        if len(mainGui.camera_list) > 1 and len(mainGui.sorted_pos) > 0:
            for i, subset in enumerate(reversed(mainGui.sorted_pos)):
                x, y = self._clean_correspondences(subset)
                mainGui.drawcross_in_all_cams(
                    names[i] + "_x", names[i] + "_y", x, y, use_colors[i], 3
                )

    def calib_action(self, info):
        """calib_action - initializes calibration GUI"""
        print("Starting calibration dialog")
        info.object.pass_init = False
        print("Active parameters set")
        print(info.object.exp1.active_params.yaml_path)
        calib_gui = CalibrationGUI(info.object.exp1.active_params.yaml_path)
        calib_gui.configure_traits()

    def detection_gui_action(self, info):
        """activating detection GUI"""
        print("Starting detection GUI dialog")
        info.object.pass_init = False
        print("Active parameters set")
        print(info.object.exp1.active_params.yaml_path)
        detection_gui = DetectionGUI(info.object.exp_path)
        detection_gui.configure_traits()

    def sequence_action(self, info):
        """sequence action - implements binding to the sequence plugin
        selected in mainGui.plugins.sequence_alg ("default" runs the core
        pipeline, via the same loader as any other plugin)."""
        mainGui = info.object
        try:
            ptv.run_sequence_plugin(mainGui)
        except Exception as e:
            from pyface.api import warning

            warning(
                info.ui.control,
                _plugin_error_message("sequence", mainGui.plugins.sequence_alg, e),
            )

    def track_no_disp_action(self, info):
        """track_no_disp_action - implements binding to the tracking plugin
        selected in mainGui.plugins.track_alg ("default" runs the core
        pipeline, via the same loader as any other plugin)."""
        mainGui = info.object
        try:
            ptv.run_tracking_plugin(mainGui)
            print("tracking without display finished")
        except Exception as e:
            from pyface.api import warning

            warning(
                info.ui.control,
                _plugin_error_message("tracking", mainGui.plugins.track_alg, e),
            )

    def track_disp_action(self, info):
        """tracking with display - not implemented"""
        info.object.clear_plots(remove_background=False)

    def track_back_action(self, info):
        """tracking back action"""
        mainGui = info.object
        print("Starting back tracking")
        if hasattr(mainGui, "tracker") and mainGui.tracker is not None:
            mainGui.tracker.full_backward()
            track_cfg = mainGui.exp1.pm.parameters.get("track", {})
            if track_cfg.get("postprocess", True):
                stats = mainGui.tracker.postprocess()
                print(
                    f"Post-process links: {stats['links_before']} -> "
                    f"{stats['links_after']} ({stats})"
                )
        else:
            print(
                "No trackcorr / fast_3d tracker to run backward. two_phase already ran "
                "the direction set in Tracking Parameters (forward | both); run "
                "trackcorr or fast_3d first to use Track back."
            )

    def track_debug_with_display_action(self, info):
        """tracking with display - debugging visualization"""
        mainGui = info.object
        print("Starting tracking with display")
        panel = create_tracking_viz_panel(mainGui, num_frames=5)
        panel.configure_traits()

    def trackcorr_candidate_viewer_action(self, info):
        """Launch the interactive trackcorr candidate viewer (marimo notebook)
        as a separate browser-based app, pointed at the current experiment."""
        import subprocess

        from pyface.api import warning

        mainGui = info.object
        try:
            import marimo  # noqa: F401
        except ImportError:
            warning(
                info.ui.control,
                "marimo is not installed.\n\n"
                'Install it with: uv pip install -e ".[viz]"',
            )
            return

        seq_params = mainGui.get_parameter("sequence")
        nb_path = Path(__file__).parent / "trackcorr_debug_nb.py"
        cmd = [
            sys.executable,
            "-m",
            "marimo",
            "run",
            str(nb_path),
            "--",
            "--dataset",
            str(mainGui.exp_path),
            "--first",
            str(seq_params["first"]),
            "--last",
            str(min(int(seq_params["first"]) + 2, int(seq_params["last"]))),
            "--particle",
            "0",
        ]
        print("Launching trackcorr candidate viewer:", " ".join(cmd))
        subprocess.Popen(cmd)

    def three_d_positions(self, info):
        """Extracts and saves 3D positions from the list of correspondences"""
        mainGui = info.object
        frame = ptv.DEFAULT_FRAME_NUM
        ptv_params = mainGui.get_parameter("ptv")
        if (
            isinstance(ptv_params, dict)
            and "img_name" in ptv_params
            and ptv_params["img_name"]
        ):
            frame = ptv._extract_frame_num(ptv_params["img_name"][0])

        ptv.py_determination_proc_c(
            mainGui.num_cams,
            mainGui.sorted_pos,
            mainGui.sorted_corresp,
            mainGui.corrected,
            mainGui.cpar,
            mainGui.vpar,
            mainGui.cals,
            frame=frame,
            store=ptv._open_run_store(mainGui),
        )

    def visualize_3d_positions(self, info):
        """Open an interactive 3D plot of the current frame's rt_is positions."""
        from pyface.api import information, warning

        from .plot_3d_positions import compute_fov_bounds, create_3d_positions_panel

        mainGui = info.object
        frame = ptv.DEFAULT_FRAME_NUM
        ptv_params = mainGui.get_parameter("ptv")
        if (
            isinstance(ptv_params, dict)
            and "img_name" in ptv_params
            and ptv_params["img_name"]
        ):
            frame = ptv._extract_frame_num(ptv_params["img_name"][0])

        from openptv2.pipeline.ptv import run_store_root
        from openptv2.storage import find_existing_store

        zarr_store = find_existing_store(run_store_root(mainGui))  # the active YAML's store
        if zarr_store is None:
            warning(
                info.ui.control,
                f"No 3D positions found for frame {frame}.\n\n"
                f"Run '3D Positions -> 3D positions' first to populate the RunStore.",
            )
            return

        # Clamp axes to the measurement volume (field of view) from the
        # criteria/volume parameters so out-of-volume outliers don't squash
        # the plot.
        bounds = None
        try:
            bounds = compute_fov_bounds(mainGui.vpar, mainGui.cpar, mainGui.cals)
        except Exception:
            bounds = None

        panel = create_3d_positions_panel(zarr_store, frame, bounds=bounds)
        if panel.figure.axes and not panel.figure.axes[0].collections:
            information(
                info.ui.control,
                f"{zarr_store} contains no 3D positions to plot for frame {frame}.",
            )
            return
        panel.configure_traits()

    def visualize_3d_trajectories(self, info):
        """Open an interactive 3D plot of trajectories after tracking (max 50 frames)."""
        from pyface.api import information, warning

        from .plot_3d_positions import compute_fov_bounds
        from .plot_3d_trajectories import create_3d_trajectories_panel

        mainGui = info.object
        seq_params = mainGui.get_parameter("sequence")
        seq_first = seq_params["first"]
        seq_last = seq_params["last"]

        from openptv2.pipeline.ptv import run_store_root
        from openptv2.storage import find_existing_store

        zarr_store = find_existing_store(run_store_root(mainGui))  # the active YAML's store
        if zarr_store is None:
            warning(
                info.ui.control,
                f"No RunStore (run.zarr) found in {mainGui.exp_path}.\n\n"
                f"Run tracking first to generate trajectories.",
            )
            return

        bounds = None
        try:
            bounds = compute_fov_bounds(mainGui.vpar, mainGui.cpar, mainGui.cals)
        except Exception:
            bounds = None

        panel = create_3d_trajectories_panel(
            mainGui.exp_path, seq_first, seq_last, bounds=bounds
        )
        if panel.figure.axes and not panel.figure.axes[0].lines:
            information(
                info.ui.control,
                f"No 3D trajectories found in frame range {seq_first}..{seq_last}.",
            )
            return
        panel.configure_traits()

    def detect_part_track(self, info):
        """track detected particles"""
        mainGui = info.object
        mainGui.clear_plots(remove_background=False)
        store = ptv._open_run_store(mainGui)

        seq_params = info.object.get_parameter("sequence")
        seq_first = seq_params["first"]
        seq_last = seq_params["last"]
        base_names = seq_params["base_name"]
        short_base_names = info.object.target_filenames

        info.object.overlay_set_images(base_names, seq_first, seq_last)

        print("Starting detect_part_track")
        x1_a, x2_a, y1_a, y2_a = [], [], [], []
        x1_first, y1_first = [], []
        for i in range(info.object.num_cams):
            x1_a.append([])
            x2_a.append([])
            y1_a.append([])
            y2_a.append([])
            x1_first.append([])
            y1_first.append([])

        for i_cam in range(info.object.num_cams):
            for i_seq in range(seq_first, seq_last + 1):
                intx_green, inty_green = [], []
                intx_blue, inty_blue = [], []

                targets = ptv.read_targets(
                    short_base_names[i_cam], i_seq, store=store, cam_idx=i_cam
                )

                for t in targets:
                    if t.tnr() > -1:
                        intx_green.append(t.pos()[0])
                        inty_green.append(t.pos()[1])
                    else:
                        intx_blue.append(t.pos()[0])
                        inty_blue.append(t.pos()[1])

                if i_seq == seq_first:
                    x1_first[i_cam] = x1_first[i_cam] + intx_green + intx_blue
                    y1_first[i_cam] = y1_first[i_cam] + inty_green + inty_blue
                else:
                    x1_a[i_cam] = x1_a[i_cam] + intx_green
                    x2_a[i_cam] = x2_a[i_cam] + intx_blue
                    y1_a[i_cam] = y1_a[i_cam] + inty_green
                    y2_a[i_cam] = y2_a[i_cam] + inty_blue

        for i_cam in range(info.object.num_cams):
            if x1_first[i_cam]:
                info.object.camera_list[i_cam].drawcross(
                    "x_tr_first",
                    "y_tr_first",
                    x1_first[i_cam],
                    y1_first[i_cam],
                    "orange",
                    4,
                )
            info.object.camera_list[i_cam].drawcross(
                "x_tr_gr", "y_tr_gr", x1_a[i_cam], y1_a[i_cam], "green", 3
            )
            info.object.camera_list[i_cam].drawcross(
                "x_tr_bl", "y_tr_bl", x2_a[i_cam], y2_a[i_cam], "blue", 2
            )
            info.object.camera_list[i_cam]._plot.request_redraw()

        print("Finished detect_part_track")

    def traject_action_flowtracks(self, info):
        """Shows trajectories reading and organizing by flowtracks (calls shared utility)."""
        info.object.clear_plots(remove_background=False)

        # Compute trajectories using flowtracks utility
        from .flowtracks_utils import compute_flowtracks_trajectories_from_guiobj

        results = compute_flowtracks_trajectories_from_guiobj(info.object)

        # Draw trajectories on camera views
        for i_cam in range(info.object.num_cams):
            info.object.camera_list[i_cam].drawcross(
                "heads_x",
                "heads_y",
                results["heads_x"][i_cam],
                results["heads_y"][i_cam],
                "red",
                3,
            )
            info.object.camera_list[i_cam].drawcross(
                "tails_x",
                "tails_y",
                results["tails_x"][i_cam],
                results["tails_y"][i_cam],
                "green",
                2,
            )
            info.object.camera_list[i_cam].drawcross(
                "ends_x",
                "ends_y",
                results["ends_x"][i_cam],
                results["ends_y"][i_cam],
                "orange",
                3,
            )

    def plugin_action(self, info):
        """Configure plugins by using GUI"""
        info.object.plugins.read()
        result = info.object.plugins.configure_traits()

        # Save plugin selections back to parameters if user clicked OK
        if result:
            info.object.plugins.save()
            print("Plugin configuration saved to parameters")

    def ptv_is_to_paraview(self, info):
        """Button that runs the ptv_is.# conversion to Paraview (calls utility function)"""
        info.object.clear_plots(remove_background=False)
        seq_params = info.object.get_parameter("sequence")
        seq_first = seq_params["first"]
        info.object.load_set_seq_image(seq_first, display_only=True)
        from .flowtracks_utils import export_ptv_is_to_paraview

        export_ptv_is_to_paraview()


class RenameRunDialog(HasTraits):
    new_name = Str()

    traits_view = View(
        Item("new_name", label="New Run Name:"),
        title="Rename Parameter Set",
        kind="modal",
        buttons=["OK", "Cancel"],
        width=350,
    )


# ----------------------------------------------------------------
# Actions associated with right mouse button clicks (treeeditor)
# ---------------------------------------------------------------
ConfigMainParams = Action(
    name="Main parameters", action="handler.configure_main_par(editor,object)"
)
ConfigCalibParams = Action(
    name="Calibration parameters",
    action="handler.configure_cal_par(editor,object)",
)
ConfigTrackParams = Action(
    name="Tracking parameters",
    action="handler.configure_track_par(editor,object)",
)
SetAsDefault = Action(name="Set as active", action="handler.set_active(editor,object)")
CopySetParams = Action(
    name="Copy set of parameters",
    action="handler.copy_set_params(editor,object)",
)
RenameSetParams = Action(
    name="Rename run", action="handler.rename_set_params(editor,object)"
)
DeleteSetParams = Action(
    name="Delete run", action="handler.delete_set_params(editor,object)"
)

# -----------------------------------------
# Defines the menubar
# ------------------------------------------
menu_bar = MenuBar(
    Menu(
        Action(name="New", action="new_action"),
        Action(name="Open", action="open_action"),
        Action(name="Save As", action="saveas_action"),
        Action(name="Exit", action="exit_action"),
        name="File",
    ),
    Menu(Action(name="Init / Reload", action="init_action"), name="Start"),
    Menu(
        Action(
            name="High pass filter",
            action="highpass_action",
            enabled_when="pass_init",
        ),
        Action(
            name="Image coord",
            action="img_coord_action",
            enabled_when="pass_init",
        ),
        Action(
            name="Correspondences",
            action="corresp_action",
            enabled_when="pass_init",
        ),
        name="Preprocess",
    ),
    Menu(
        Action(
            name="3D positions",
            action="three_d_positions",
            enabled_when="pass_init",
        ),
        Action(
            name="Visualize 3D positions",
            action="visualize_3d_positions",
            enabled_when="pass_init",
        ),
        name="3D Positions",
    ),
    Menu(
        Action(
            name="Create calibration",
            action="calib_action",
            enabled_when="pass_init",
        ),
        name="Calibration",
    ),
    Menu(
        Action(
            name="Sequence without display",
            action="sequence_action",
            enabled_when="pass_init",
        ),
        name="Sequence",
    ),
    Menu(
        Action(
            name="Detected Particles",
            action="detect_part_track",
            enabled_when="pass_init",
        ),
        Action(
            name="Visualize 3D positions",
            action="visualize_3d_positions_sequence_action",
            enabled_when="pass_init",
        ),
        Action(
            name="Tracking without display",
            action="track_no_disp_action",
            enabled_when="pass_init",
        ),
        Action(
            name="Tracking backwards",
            action="track_back_action",
            enabled_when="pass_init",
        ),
        Action(
            name="Debugging with display",
            action="track_debug_with_display_action",
            enabled_when="pass_init",
        ),
        Action(
            name="trackcorr candidate viewer (interactive)",
            action="trackcorr_candidate_viewer_action",
            enabled_when="pass_init",
        ),
        Action(
            name="Show trajectories",
            action="traject_action_flowtracks",
            enabled_when="pass_init",
        ),
        Action(
            name="Save Paraview files",
            action="ptv_is_to_paraview",
            enabled_when="pass_init",
        ),
        Action(
            name="Visualize 3D trajectories",
            action="visualize_3d_trajectories",
            enabled_when="pass_init",
        ),
        name="Tracking",
    ),
    Menu(Action(name="Select plugin", action="plugin_action"), name="Plugins"),
    Menu(
        Action(name="Detection GUI demo", action="detection_gui_action"),
        name="Detection demo",
    ),
    Menu(
        Action(
            name="Draw mask",
            action="draw_mask_action",
            enabled_when="pass_init",
        ),
        name="Drawing mask",
    ),
    Menu(
        Action(name="Draw trajectory ROI", action="draw_trajectory_roi_action"),
        name="Trajectory ROI",
    ),
)

# ----------------------------------------
# tree editor for the Experiment() class
#
tree_editor_exp = TreeEditor(
    nodes=[
        TreeNode(
            node_for=[Experiment],
            auto_open=True,
            children="",
            label="=Experiment",
        ),
        TreeNode(
            node_for=[Experiment],
            auto_open=True,
            children="paramsets",
            label="=Parameters",
            add=[Paramset],
            menu=Menu(CopySetParams),
        ),
        TreeNode(
            node_for=[Paramset],
            auto_open=True,
            children="",
            label="name",
            menu=Menu(
                CopySetParams,
                RenameSetParams,
                DeleteSetParams,
                Separator(),
                ConfigMainParams,
                ConfigCalibParams,
                ConfigTrackParams,
                Separator(),
                SetAsDefault,
            ),
        ),
    ],
    editable=False,
)


# -------------------------------------------------------------------------
class Plugins(HasTraits):
    """Sequence-plugin picker only. Tracker selection now lives entirely in
    Tracking Parameters (parameter_gui.Tracking_Params) -- one place for
    tracker + direction + postprocess, instead of splitting it across this
    dialog and Tracking Parameters. ``track_alg`` stays as the attribute
    ptv.run_tracking_plugin() falls back to (and TrackHandler keeps it in
    sync on every save), but it's no longer user-editable here."""

    track_alg = Enum("default")
    sequence_alg = Enum("default")

    view = View(
        Item(name="sequence_alg", label="Sequence:"),
        buttons=["OK"],
        title="Plugins",
    )

    def __init__(self, experiment=None):
        self.experiment = experiment
        self.read()

    def read(self):
        """Rescan available plugins from disk every time this is called
        (built-ins + entry points + the experiment-local plugins/ dir), so a
        plugin file dropped in while the GUI is open shows up immediately —
        no experiment reload required. Restores the previously-saved
        selection if it's still available, otherwise falls back to
        "default" explicitly (not options[0] — sorted order is not
        "default"-first)."""
        from openptv2.plugins import discover_available_plugins

        pm = getattr(self.experiment, "pm", None)
        yaml_path = getattr(pm, "yaml_path", None) if pm is not None else None

        if yaml_path is not None:
            discovered = discover_available_plugins(Path(yaml_path).parent / "plugins")
        else:
            discovered = discover_available_plugins(None)

        track_options = discovered["available_tracking"]
        seq_options = discovered["available_sequence"]

        saved = pm.parameters.get("plugins", {}) if pm is not None else {}
        selected_tracking = saved.get("selected_tracking", "default")
        selected_sequence = saved.get("selected_sequence", "default")
        if selected_tracking not in track_options:
            print(
                f"Warning: previously selected tracking plugin {selected_tracking!r} "
                "no longer available; using 'default'"
            )
            selected_tracking = "default"
        if selected_sequence not in seq_options:
            print(
                f"Warning: previously selected sequence plugin {selected_sequence!r} "
                "no longer available; using 'default'"
            )
            selected_sequence = "default"

        self.add_trait("track_alg", Enum(*track_options))
        self.add_trait("sequence_alg", Enum(*seq_options))
        self.track_alg = selected_tracking
        self.sequence_alg = selected_sequence

        print(f"Available plugins: tracking={track_options}, sequence={seq_options}")
        print(
            f"Selected plugins: tracking={self.track_alg}, sequence={self.sequence_alg}"
        )

    def save(self):
        """Persist the selection into pm.parameters and save to disk."""
        pm = getattr(self.experiment, "pm", None)
        if pm is None:
            return
        plugins_params = dict(pm.parameters.get("plugins", {}))
        plugins_params["selected_tracking"] = self.track_alg
        plugins_params["selected_sequence"] = self.sequence_alg
        pm.parameters["plugins"] = plugins_params
        if self.experiment is not None and hasattr(self.experiment, "save_active"):
            self.experiment.save_active()
        print(
            f"Saved plugin selections: tracking={self.track_alg}, "
            f"sequence={self.sequence_alg}"
        )


# ----------------------------------------------
class MainGUI(HasTraits):
    """MainGUI is the main class under which the Model-View-Control
    (MVC) model is defined"""

    camera_list = List(Instance(CameraWindow))
    pass_init = Bool(False)
    update_thread_plot = Bool(False)
    selected = Instance(CameraWindow)
    exp1 = Instance(Experiment)
    yaml_file = Path()
    exp_path = Path()
    num_cams = Int(0)
    orig_names = List()
    orig_images = List()

    # Defines GUI view --------------------------
    view = View(
        VSplit(
            VGroup(
                HGroup(
                    Item(
                        name="exp1",
                        editor=tree_editor_exp,
                        show_label=False,
                        width=-400,
                        resizable=False,
                    ),
                    Item(
                        "camera_list",
                        style="custom",
                        editor=ListEditor(
                            use_notebook=True,
                            deletable=False,
                            dock_style="tab",
                            page_name=".name",
                            selected="selected",
                        ),
                        show_label=False,
                    ),
                    show_left=False,
                ),
            ),
            # Removed message_window from view
        ),
        title="OpenPTV2 GUI " + openptv_version,
        id="main_view",
        width=1.0,
        height=1.0,
        resizable=True,
        handler=TreeMenuHandler(),  # <== Handler class is attached
        menubar=menu_bar,
    )

    def _selected_changed(self):
        self.current_camera = int(self.selected.name.split(" ")[1]) - 1

    # ---------------------------------------------------
    # Constructor and Chaco windows initialization
    # ---------------------------------------------------
    def __init__(self, yaml_file: Path, experiment: Experiment):
        super(MainGUI, self).__init__()
        if not yaml_file.is_file() or yaml_file.suffix not in {".yaml", ".yml"}:
            raise ValueError("yaml_file must be a valid YAML file")
        self.exp_path = yaml_file.parent
        self.exp1 = experiment
        # a save over a YAML that changed on disk asks first (decision 12)
        self.exp1.on_yaml_changed = _ask_yaml_changed
        self.plugins = Plugins(experiment=self.exp1)

        # Set the active paramset to the provided YAML file
        # for idx, paramset in enumerate(self.exp1.paramsets):
        #     if hasattr(paramset, 'yaml_path') and Path(paramset.yaml_path).resolve() == yaml_file.resolve():
        #         self.exp1.set_active(idx)
        #         print(f"Set active parameter set to: {paramset.name}")
        #         break

        # Get configuration from Experiment's ParameterManager
        print(f"Initializing MainGUI with parameters from {yaml_file}")
        ptv_params = self.exp1.get_parameter("ptv")
        if ptv_params is None:
            raise ValueError("PTV parameters not found in the provided YAML file")

        self.num_cams = self.exp1.get_n_cam()
        self.orig_names = ptv_params["img_name"]
        self.orig_images = [
            img_as_ubyte(np.zeros((ptv_params["imy"], ptv_params["imx"])))
            for _ in range(self.num_cams)
        ]

        self.current_camera = 0
        # Restore the four colors for camera windows
        colors = ["yellow", "green", "red", "blue"]
        # If more than 4 cameras, repeat colors as needed
        cam_colors = (colors * ((self.num_cams + 3) // 4))[: self.num_cams]
        self.camera_list = [
            CameraWindow(cam_colors[i], f"Camera {i + 1}") for i in range(self.num_cams)
        ]

        for i in range(self.num_cams):
            self.camera_list[i].on_trait_change(self.right_click_process, "rclicked")

        # Ensure the active parameter set is the first in the paramsets list for correct tree display
        if hasattr(self.exp1, "active_params") and self.exp1.active_params is not None:
            active_yaml = Path(self.exp1.active_params.yaml_path)
            # Find the index of the active paramset
            idx = next(
                (
                    i
                    for i, p in enumerate(self.exp1.paramsets)
                    if hasattr(p, "yaml_path")
                    and Path(p.yaml_path).resolve() == active_yaml.resolve()
                ),
                None,
            )
            if idx is not None and idx != 0:
                # Move active paramset to the front
                self.exp1.paramsets.insert(0, self.exp1.paramsets.pop(idx))
                self.exp1.set_active(0)

    def get_parameter(self, key):
        """Delegate parameter access to experiment"""
        return self.exp1.get_parameter(key)

    def ensure_res_directory_ready(self) -> Path:
        """Create or validate the experiment res directory before writing outputs."""
        res_dir = self.exp_path / "res"
        if res_dir.exists():
            if res_dir.is_dir():
                print(
                    f"Warning: output directory {res_dir} already exists; "
                    f"PyPTV will overwrite files there."
                )
            else:
                raise NotADirectoryError(
                    f"Output path {res_dir} exists but is not a directory; "
                    f"cannot use it as the PyPTV result directory."
                )
        else:
            print(f"Creating output directory {res_dir}")
            try:
                res_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                ptv._raise_output_write_error(str(res_dir), exc)

        # Delegate probe/writeability checks to the shared helper in ptv
        ptv._ensure_directory_writable(str(res_dir), "Result output")
        print(f"Output directory {res_dir} is writable.")

        return res_dir

    def right_click_process(self):
        """Shows a line in camera color code corresponding to a point on another camera's view plane"""

        # Reset unconditionally, before any branch below can return early --
        # every branch used to reset this only on its own success path, so
        # any early return (no sorted_pos yet, no close match, degenerate
        # point) left rclicked stuck at 1. Traits' on_trait_change does not
        # fire for a same-value reassignment (1 -> 1), so the next right
        # click in that camera pane was then silently swallowed until some
        # other code path happened to reset it back to 0.
        self.camera_list[self.current_camera].rclicked = 0

        if hasattr(self, "_tracking_debug_active") and self._tracking_debug_active:
            self._tracking_debug_click()
            return

        num_points = 2

        if hasattr(self, "sorted_pos") and self.sorted_pos is not None:
            plot_epipolar = True
        else:
            plot_epipolar = False

        if plot_epipolar:
            i = self.current_camera
            point = np.array(
                [
                    self.camera_list[i]._click_tool.x,
                    self.camera_list[i]._click_tool.y,
                ],
                dtype="float64",
            )

            # find closest point in the sorted_pos
            for pos_type in self.sorted_pos:  # quadruplet, triplet, pair
                distances = np.linalg.norm(pos_type[i] - point, axis=1)
                # next test prevents failure with empty quadruplets or triplets
                if len(distances) > 0 and np.min(distances) < 5:
                    point = pos_type[i][np.argmin(distances)]

            if not np.allclose(point, [0.0, 0.0]):
                # mark the point with a circle
                c = str(np.random.rand())[2:]
                self.camera_list[i].drawcross(
                    "right_p_x0" + c,
                    "right_p_y0" + c,
                    point[0],
                    point[1],
                    "cyan",
                    3,
                    marker="circle",
                )

                # look for points along epipolars for other cameras
                from openptv2.gui import ptv

                cpar = ptv._populate_cpar(
                    self.exp1.pm.get_section("ptv"), self.num_cams
                )
                vpar = ptv._populate_vpar(self.exp1.pm.get_section("criteria"))

                for j in range(self.num_cams):
                    if i == j:
                        continue
                    pts = epipolar_curve(
                        point,
                        self.cals[i],
                        self.cals[j],
                        num_points,
                        cpar,
                        vpar,
                    )

                    if len(pts) > 1:
                        self.camera_list[j].drawline(
                            "right_cl_x" + c,
                            "right_cl_y" + c,
                            pts[0, 0],
                            pts[0, 1],
                            pts[-1, 0],
                            pts[-1, 1],
                            self.camera_list[i].cam_color,
                            band_px=_eps0_band_px(vpar, cpar),
                        )

                self.camera_list[i].rclicked = 0

    def visualize_3d_positions_sequence_action(self, info):
        """Open an interactive multi-frame 3D scatter of detected/triangulated
        positions across the sequence (Tracking -> Visualize 3D positions):
        one color per frame, hover to identify a dot, click to select up to a
        few and print their pairwise displacement/velocity/acceleration."""
        from pyface.api import information

        from .plot_3d_positions import (
            compute_fov_bounds,
            create_3d_positions_sequence_panel,
        )

        mainGui = info.object
        seq_params = mainGui.get_parameter("sequence")
        seq_first = seq_params["first"]
        seq_last = seq_params["last"]

        bounds = None
        try:
            bounds = compute_fov_bounds(mainGui.vpar, mainGui.cpar, mainGui.cals)
        except Exception:
            bounds = None

        panel = create_3d_positions_sequence_panel(
            mainGui.exp_path, seq_first, seq_last, bounds=bounds
        )
        if getattr(panel.figure, "_n_points", 1) == 0:
            information(
                info.ui.control,
                f"No 3D positions found in frame range {seq_first}..{seq_last}.\n\n"
                f"Run '3D Positions -> 3D positions' (or Sequence/Tracking) first.",
            )
            return
        panel.configure_traits()

    def _tracking_debug_click(self):
        """Handle right-click in tracking debug mode.

        Strategy: Find closest matched point in sorted_pos, then draw
        its matched positions in other cameras and search volume for next frames.
        """
        print("[DEBUG] _tracking_debug_click called")

        if not hasattr(self, "cals") or not self.cals:
            print("[DEBUG] No calibrations available. Run Init first.")
            return

        try:
            i = self.current_camera
            click_x = self.camera_list[i]._click_tool.x
            click_y = self.camera_list[i]._click_tool.y

            print(f"[DEBUG] Click at camera {i}: ({click_x:.1f}, {click_y:.1f})")

            if not hasattr(self, "sorted_pos") or self.sorted_pos is None:
                print("[DEBUG] No sorted_pos available.")
                if hasattr(self, "detections") and self.detections:
                    print("[DEBUG] Detections exist but correspondences not run.")
                    print(
                        "[DEBUG] Please run: Process menu → 'Correspondences' (Stereo Matching)"
                    )
                else:
                    print("[DEBUG] No detections found.")
                    print("[DEBUG] Please run first: Process menu → 'Detect Targets'")
                return

            point = np.array([click_x, click_y], dtype="float64")

            found_point = None
            found_idx = None
            found_type = None

            for idx, pos_type in enumerate(self.sorted_pos):
                print(
                    f"[DEBUG] Checking pos_type {idx}, shape: {[p.shape for p in pos_type]}"
                )
                distances = np.linalg.norm(pos_type[i] - point, axis=1)
                if len(distances) > 0 and np.min(distances) < 20:
                    min_idx = np.argmin(distances)
                    print(
                        f"[DEBUG] Found close match in pos_type {idx}, min_idx={min_idx}, shape of pos_type[i]: {pos_type[i].shape}"
                    )
                    if min_idx >= pos_type[i].shape[1]:
                        print(
                            f"[DEBUG] Index {min_idx} out of bounds, skipping this pos_type"
                        )
                        continue
                    found_point = pos_type[i][:, min_idx]
                    found_idx = min_idx
                    found_type = pos_type
                    print(
                        f"[DEBUG] Found closest match at idx {min_idx}, dist={distances[min_idx]:.1f}"
                    )
                    break

            if found_point is None:
                print("[DEBUG] No close match found in sorted_pos")
                return

            print(
                f"[DEBUG] Matched point in cam {i}: ({found_point[0]:.1f}, {found_point[1]:.1f})"
            )

            self._draw_tracking_debug_matches(i, found_point, found_idx, found_type)

            self.camera_list[i].rclicked = 0

        except Exception as e:
            import traceback

            print(f"Error in tracking debug: {e}")
            traceback.print_exc()

    def _draw_tracking_debug_matches(self, cam_idx, point, match_idx, pos_type):
        """Draw matched points and search volume for the selected particle."""
        from openptv2.algorithms.orientation import point_positions
        from openptv2.algorithms.parameter_converters import (
            convert_optv_calibrations,
            get_track_par_tuple,
        )
        from openptv2.epipolar import epipolar_curve
        from openptv2.gui import ptv
        from openptv2.gui.tracking_debug_utils import (
            compute_search_bounds_3d,
            project_search_volume_to_camera,
        )

        params = self.exp1.pm.parameters
        tpar = get_track_par_tuple(params)

        cpar = ptv._populate_cpar(params["ptv"], self.num_cams)
        vpar = ptv._populate_vpar(params["criteria"])

        py_cals = convert_optv_calibrations(self.cals)

        print(f"[DEBUG] Drawing matched positions from cam {cam_idx}")

        matched_positions = []
        for j in range(self.num_cams):
            pos_in_cam = pos_type[j][:, match_idx]
            matched_positions.append(pos_in_cam)
            print(
                f"[DEBUG] Match in cam {j}: ({pos_in_cam[0]:.1f}, {pos_in_cam[1]:.1f})"
            )

            if j != cam_idx:
                pts = epipolar_curve(
                    point,
                    self.cals[cam_idx],
                    self.cals[j],
                    2,
                    cpar,
                    vpar,
                )
                if len(pts) >= 2:
                    self.camera_list[j].drawline(
                        f"debug_epi_{cam_idx}_{j}_x",
                        f"debug_epi_{cam_idx}_{j}_y",
                        pts[0, 0],
                        pts[0, 1],
                        pts[-1, 0],
                        pts[-1, 1],
                        "cyan",
                    )

        marker_color = "orange" if cam_idx == 0 else "green"
        self.camera_list[cam_idx].drawcross(
            "debug_match_x",
            "debug_match_y",
            [point[0]],
            [point[1]],
            marker_color,
            4,
            marker="circle",
        )

        for j in range(self.num_cams):
            if j != cam_idx:
                self.camera_list[j].drawcross(
                    f"debug_match_{j}_x",
                    f"debug_match_{j}_y",
                    [matched_positions[j][0]],
                    [matched_positions[j][1]],
                    "green",
                    3,
                    marker="circle",
                )

        target_arr = np.array(
            [
                [
                    [pos[0], pos[1], 1.0] if pos[0] != 0 or pos[1] != 0 else [0, 0, 0]
                    for pos in matched_positions
                ]
            ]
        )

        pos_3d, valid = point_positions(target_arr, cpar.mm, py_cals, vpar)

        if valid:
            print(
                f"[DEBUG] 3D position: ({pos_3d[0, 0]:.2f}, {pos_3d[0, 1]:.2f}, {pos_3d[0, 2]:.2f})"
            )

            for frame_offset in [1, 2, 3]:
                velocity = np.array([0.0, 0.0, 0.0])
                min_b, max_b = compute_search_bounds_3d(
                    pos_3d[0],
                    velocity,
                    tpar.dvxmin,
                    tpar.dvxmax,
                    tpar.dvymin,
                    tpar.dvymax,
                    tpar.dvzmin,
                    tpar.dvzmax,
                    tpar.dacc,
                    frame_offset,
                )

                if frame_offset == 1:
                    search_color = "green"
                elif frame_offset == 2:
                    search_color = "yellow"
                else:
                    search_color = "orange"

                for cam_num in range(self.num_cams):
                    bounds_2d = project_search_volume_to_camera(
                        min_b, max_b, py_cals[cam_num], cpar.mm
                    )

                    self.camera_list[cam_num].drawrect(
                        f"search_{frame_offset}_{cam_num}_x",
                        f"search_{frame_offset}_{cam_num}_y",
                        bounds_2d["left"],
                        bounds_2d["right"],
                        bounds_2d["up"],
                        bounds_2d["down"],
                        search_color,
                        1,
                    )

            print(
                "[DEBUG] Search volumes drawn for t+1 (green), t+2 (yellow), t+3 (orange)"
            )
        else:
            print("[DEBUG] Could not triangulate 3D position")

        for cam in self.camera_list:
            cam._plot.request_redraw()

    def _draw_tracking_debug_visualization(self, tracker, particle_idx, pos_3d):
        """Draw search volumes and candidates for the selected particle."""
        from openptv2.epipolar import epipolar_curve
        from openptv2.gui.tracking_debug_utils import (
            compute_search_bounds_3d,
            project_search_volume_to_camera,
        )

        fb = tracker.run_info.fb
        cpar = tracker.run_info.cpar
        cals = tracker.run_info.cals
        vpar = tracker.run_info.vpar
        tpar = tracker.run_info.tpar

        velocity = np.array([0.0, 0.0, 0.0])

        volumes = []
        for frame_offset in [1, 2, 3]:
            min_b, max_b = compute_search_bounds_3d(
                pos_3d,
                velocity,
                tpar.dvxmin,
                tpar.dvxmax,
                tpar.dvymin,
                tpar.dvymax,
                tpar.dvzmin,
                tpar.dvzmax,
                tpar.dacc,
                frame_offset,
            )

            cam_bounds = []
            for cal in cals:
                b = project_search_volume_to_camera(min_b, max_b, cal, cpar)
                cam_bounds.append(b)

            volumes.append({"frame_offset": frame_offset, "camera_bounds": cam_bounds})

        colors = ["green", "yellow", "orange"]
        for vol in volumes:
            frame_offset = vol["frame_offset"]
            color = colors[frame_offset - 1]
            cam_bounds = vol["camera_bounds"]

            for cam_idx, bounds in enumerate(cam_bounds):
                if cam_idx >= len(self.camera_list):
                    continue
                cam = self.camera_list[cam_idx]
                unique = f"dbg_{frame_offset}_{cam_idx}"
                cam.drawline(
                    f"{unique}_x",
                    f"{unique}_y",
                    bounds.left,
                    bounds.up,
                    bounds.right,
                    bounds.down,
                    color,
                )

        next_frame = fb.buf[2] if len(fb.buf) > 2 else None
        if next_frame and hasattr(next_frame, "targets"):
            vol = volumes[0]
            for cam_idx in range(len(vol["camera_bounds"])):
                bounds = vol["camera_bounds"][cam_idx]
                targets = next_frame.targets[cam_idx]

                for i in range(next_frame.num_targets[cam_idx]):
                    tgt = targets[i]
                    if tgt.get_pnr() < 0:
                        continue
                    pos = tgt.get_pos()
                    x, y = pos[0], pos[1]

                    in_bounds = (
                        bounds.left <= x <= bounds.right
                        and bounds.up <= y <= bounds.down
                    )
                    if in_bounds:
                        dist = np.sqrt((x - bounds.left) ** 2 + (y - bounds.up) ** 2)
                        if dist < tpar.dvxmin + 5:
                            c = "green"
                        elif dist < tpar.dvxmax:
                            c = "yellow"
                        else:
                            c = "red"
                        self.camera_list[cam_idx].drawcross(
                            f"cand_{cam_idx}_{i}_x",
                            f"cand_{cam_idx}_{i}_y",
                            [x],
                            [y],
                            c,
                            3,
                        )

        for cam_idx in range(len(cals)):
            click_pos = np.array([0.0, 0.0])
            for i in range(fb.buf[1].num_targets[cam_idx]):
                tgt = fb.buf[1].targets[cam_idx][i]
                if tgt.get_pnr() == particle_idx:
                    click_pos = np.array([tgt.get_pos()[0], tgt.get_pos()[1]])
                    break

            for other_cam in range(len(cals)):
                if other_cam == cam_idx:
                    continue
                pts = epipolar_curve(
                    click_pos, cals[cam_idx], cals[other_cam], 2, cpar, vpar
                )
                if len(pts) >= 2:
                    self.camera_list[other_cam].drawline(
                        f"epi_{cam_idx}_{other_cam}_x",
                        f"epi_{cam_idx}_{other_cam}_y",
                        pts[0, 0],
                        pts[0, 1],
                        pts[-1, 0],
                        pts[-1, 1],
                        "cyan",
                    )

        print("Search volumes drawn for frames t+1 (green), t+2 (yellow), t+3 (orange)")
        print("Epipolar lines (cyan) from particle to other cameras")

        for cam in self.camera_list:
            cam._plot.request_redraw()

    def create_plots(self, images, is_float=False) -> None:
        """Create plots with images

        Args:
            images (_type_): images to update
            is_float (bool, optional): _description_. Defaults to False.
        """
        print("inside create plots, images changed\n")
        for i in range(self.num_cams):
            self.camera_list[i].create_image(images[i], is_float)
            self.camera_list[i]._plot.request_redraw()

    def update_plots(self, images, is_float=False) -> None:
        """Update plots with new images

        Args:
            images (_type_): images to update
            is_float (bool, optional): _description_. Defaults to False.
        """
        print("Update plots, images changed\n")
        for cam, image in zip(self.camera_list, images):
            cam.update_image(image, is_float)

    def drawcross_in_all_cams(self, str_x, str_y, x, y, color1, size1, marker="plus"):
        """
        Draws crosses in all cameras
        """
        for i, cam in enumerate(self.camera_list):
            cam.drawcross(str_x, str_y, x[i], y[i], color1, size1, marker=marker)

    def clear_plots(self, remove_background=True):
        # this function deletes all plots except basic image plot

        if not remove_background:
            index = "plot0"
        else:
            index = None

        for i in range(self.num_cams):
            plot_list = list(self.camera_list[i]._plot.plots.keys())
            if index in plot_list:
                plot_list.remove(index)
            self.camera_list[i]._plot.delplot(*plot_list[0:])
            self.camera_list[i]._plot.tools = []
            self.camera_list[i]._plot.request_redraw()
            for quiver in self.camera_list[i]._quiverplots:
                self.camera_list[i]._plot.remove(quiver)
            self.camera_list[i]._quiverplots = []
            self.camera_list[i].right_p_x0 = []
            self.camera_list[i].right_p_y0 = []
            self.camera_list[i].right_p_x1 = []
            self.camera_list[i].right_p_y1 = []

    def overlay_set_images(self, base_names: List, seq_first: int, seq_last: int):
        """Overlay set of images"""
        ptv_params = self.get_parameter("ptv")
        h_img = ptv_params["imx"]  # type: ignore
        v_img = ptv_params["imy"]  # type: ignore

        if ptv_params.get("splitter", False):
            temp_img = img_as_ubyte(np.zeros((v_img * 2, h_img * 2)))
            for seq in range(seq_first, seq_last):
                imname = Path(base_names[0] % seq)  # type: ignore
                if imname.exists():
                    _ = imread(imname)
                    if _.ndim > 2:
                        _ = rgb2gray(_)
                    temp_img = np.max([temp_img, _], axis=0)

            list_of_images = ptv.image_split(
                temp_img, order=ptv_params.get("splitter_order")
            )
            for cam_id in range(self.num_cams):
                self.camera_list[cam_id].update_image(
                    img_as_ubyte(list_of_images[cam_id])
                )  # type: ignore
        else:
            for cam_id in range(self.num_cams):
                temp_img = img_as_ubyte(np.zeros((v_img, h_img)))
                for seq in range(seq_first, seq_last):
                    base_name = base_names[cam_id]
                    if base_name in ("--", "---", None):
                        continue
                    if "%" in base_name:
                        imname = Path(base_name % seq)
                    else:
                        imname = Path(base_name)
                    if imname.exists():
                        _ = imread(imname)
                        if _.ndim > 2:
                            _ = rgb2gray(_)
                        temp_img = np.max([temp_img, _], axis=0)
                self.camera_list[cam_id].update_image(temp_img)  # type: ignore

    def load_disp_image(
        self, img_name: str, j: int, display_only: bool = False, frame_num: int = 0
    ):
        """Load and display single image"""
        try:
            resolved_name = ptv._frame_image_name(img_name, frame_num)
            temp_img = imread(resolved_name if resolved_name.exists() else img_name)
            if temp_img.ndim > 2:
                temp_img = rgb2gray(temp_img[:, :, :3])
            temp_img = img_as_ubyte(temp_img)
        except IOError:
            print("Error reading file, setting zero image")
            ptv_params = self.get_parameter("ptv")
            h_img = ptv_params["imx"]
            v_img = ptv_params["imy"]
            temp_img = img_as_ubyte(np.zeros((v_img, h_img)))

        if len(temp_img) > 0:
            self.camera_list[j].update_image(temp_img)

    def load_set_seq_image(self, seq_num: int, display_only: bool = False):
        """Load and display sequence image for a specific sequence number"""
        seq_params = self.get_parameter("sequence")
        if seq_params is None:
            print("No sequence parameters found")
            return

        base_names = seq_params["base_name"]
        ptv_params = self.get_parameter("ptv")

        if ptv_params.get("splitter", False):
            # Splitter mode - load one image and split it
            resolved_name = ptv._frame_image_name(base_names[0], seq_num)
            if resolved_name.exists():
                temp_img = imread(resolved_name)
                if temp_img.ndim > 2:
                    temp_img = rgb2gray(temp_img[:, :, :3])
                splitted_images = ptv.image_split(
                    temp_img, order=ptv_params.get("splitter_order")
                )
                for i in range(self.num_cams):
                    self.camera_list[i].update_image(img_as_ubyte(splitted_images[i]))
            else:
                print(f"Image {base_names[0]} (frame {seq_num}) does not exist")
        else:
            # Normal mode - load separate images for each camera
            for i in range(self.num_cams):
                imname = base_names[i] % seq_num
                self.load_disp_image(imname, i, display_only, frame_num=seq_num)

    def save_parameters(self):
        """Save current parameters to YAML"""
        self.exp1.save_active()
        print("Parameters saved")


def _ask_yaml_changed(path: Path) -> str:
    """The question ``Experiment.save_active`` asks when the YAML changed on
    disk since the GUI loaded it (e.g. a batch run wrote its overrides)."""
    from pyface.api import CANCEL, YES, confirm

    answer = confirm(
        None,
        f"{path.name} changed on disk since the GUI loaded it (a batch run may "
        "have written into it).\n\n"
        "Yes: overwrite it with the GUI's values.\n"
        "No: reload it, dropping the GUI's unsaved changes.\n"
        "Cancel: neither (nothing is saved, no run starts).",
        title="Parameter file changed on disk",
        cancel=True,
    )
    if answer == YES:
        return "overwrite"
    if answer == CANCEL:
        return "cancel"
    return "reload"


def printException():
    import traceback

    print("=" * 50)
    print("Exception:", sys.exc_info()[1])
    print(f"{Path.cwd()}")
    print("Traceback:")
    traceback.print_tb(sys.exc_info()[2])
    print("=" * 50)


def _has_experiment(dir_path: Path) -> bool:
    """Check if a directory contains OpenPTV experiment files (YAML parameters or legacy parameter dirs)."""
    if not dir_path.is_dir():
        return False
    try:
        if any(dir_path.glob("*parameters*.yaml")) or any(
            dir_path.glob("*parameters*.yml")
        ):
            return True
        if any(
            d.is_dir() and d.name.startswith("parameters") for d in dir_path.iterdir()
        ):
            return True
    except OSError:
        pass
    return False


def main():
    """main function"""
    import argparse

    parser = argparse.ArgumentParser(description="PyPTV GUI")
    parser.add_argument(
        "--debug-mode",
        action="store_true",
        help="Deprecated compatibility flag. Ignored in the single-engine runtime.",
    )
    parser.add_argument(
        "--engine",
        "-e",
        help="Deprecated compatibility flag. Ignored in the single-engine runtime.",
    )
    parser.add_argument(
        "--workdir",
        "-w",
        help=(
            "Active YAML parameter file (recommended) or experiment directory. "
            "Example: -w /data/exp1/parameters_Run3.yaml  "
            "Passing a YAML file sets that run as active; passing a directory "
            "activates the first YAML found (alphabetical)."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        help=(
            "Active YAML parameter file (recommended) or experiment directory. "
            "Example: openptv2-gui /data/exp1/parameters_Run3.yaml"
        ),
    )
    args = parser.parse_args()

    if args.engine or args.debug_mode:
        print(
            "Ignoring legacy engine-selection flags; openptv2 now uses a single "
            "Cython 3 runtime."
        )

    print("Using tracking engine: cython3-pure-python")

    software_path = Path.cwd().resolve()
    print(f"Running PyPTV from {software_path}")

    yaml_file = None
    exp_path = None
    exp = None

    path_arg = args.workdir or args.path
    if path_arg is not None:
        arg_path = Path(path_arg).resolve()
        # first option - suppy YAML file path and this would be your experiment
        # we will also see what are additional parameter sets exist and
        # initialize the Experiment() object
        if arg_path.is_file() and arg_path.suffix in {".yaml", ".yml"}:
            yaml_file = arg_path
            print(f"YAML parameter file provided: {yaml_file}")
            pm = ParameterManager()
            pm.from_yaml(yaml_file)

            # prepare additional yaml files for other runs if not existing
            print(f"Initialize  Experiment from {yaml_file.parent}")
            exp_path = yaml_file.parent
            exp = Experiment(pm=pm)  # ensures pm is an active parameter set
            exp.populate_runs(exp_path, active_yaml=yaml_file)
        elif arg_path.is_dir():  # second option - supply directory
            target_dir = arg_path
            if (
                not _has_experiment(target_dir)
                and (target_dir / "test_data" / "test_cavity").is_dir()
            ):
                target_dir = target_dir / "test_data" / "test_cavity"
            exp = Experiment()
            exp.populate_runs(target_dir)
            yaml_file = exp.active_params.yaml_path
            # exp.pm.from_yaml(yaml_file)
            print(f"Using top YAML file found: {yaml_file}")
        else:
            raise OSError(f"Argument must be a directory or YAML file, got: {arg_path}")
    else:
        # Fallback to candidate experiment locations:
        # 1. Current working directory (if it contains experiment yaml or parameters/)
        # 2. Local test_data/test_cavity in current working directory (repo checkout or mounted repo)
        # 3. Local test_cavity in current working directory
        # 4. Baked Docker demo at /demo/test_cavity
        # 5. Mounted /data or /data/test_data/test_cavity
        # 6. Package source checkout test_data/test_cavity
        # 7. Legacy test_cavity location
        candidate_dirs = [
            software_path,
            software_path / "test_data" / "test_cavity",
            software_path / "test_cavity",
            Path("/demo/test_cavity"),
            Path("/data"),
            Path("/data/test_data/test_cavity"),
            Path(__file__).resolve().parents[3] / "test_data" / "test_cavity",
            software_path / "gui" / "tests" / "test_cavity",
        ]
        found_exp_dir = None
        for candidate in candidate_dirs:
            if _has_experiment(candidate):
                found_exp_dir = candidate
                break

        if found_exp_dir is None:
            print(
                "No experiment given. Pass a directory or an active YAML file, "
                "e.g.:\n    openptv2-gui /data/exp1/parameters_Run3.yaml"
            )
            raise SystemExit(2)

        exp_path = found_exp_dir
        exp = Experiment()
        exp.populate_runs(exp_path)
        yaml_file = exp.active_params.yaml_path
        # exp.pm.from_yaml(yaml_file)
        print(f"Without inputs, PyPTV uses default case {yaml_file}")
        print(
            "Tip: pass the active YAML directly to choose which run loads on "
            "startup, e.g.: openptv2-gui /data/exp1/parameters_Run3.yaml"
        )

    if not yaml_file or not yaml_file.exists():
        raise OSError(f"YAML parameter file does not exist: {yaml_file}")

    print(f"Changing directory to the working folder {yaml_file.parent}")

    print(f"YAML file to be used in GUI: {yaml_file}")
    # Optional: Quality check on the YAML file
    try:
        with open(yaml_file) as f:
            ydata = yaml.safe_load(f)
            print("\n--- YAML OUTPUT ---")
            print(yaml.dump(ydata, default_flow_style=False, sort_keys=False))

        # print('\n--- ParameterManager parameters ---')
        # print(dict(exp.pm.parameters))
    except Exception as exc:
        print(f"Error reading or validating YAML file: {exc}")

    try:
        os.chdir(yaml_file.parent)
        main_gui = MainGUI(yaml_file, exp)
        main_gui.configure_traits()
    except OSError:
        print("Something wrong with the software or folder")
        printException()
    finally:
        print(f"Changing back to the original {software_path}")
        os.chdir(software_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("An error occurred in the main function:")
        print(e)
        printException()
        sys.exit(1)
