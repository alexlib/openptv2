# First Steps with OpenPTV2

> **New here?** Start with the [Your First Tracking tutorial](tutorials/getting_started_tutorial.md) —
> it walks through the bundled `test_cavity` example in the GUI in 10 minutes,
> step by step. This page covers the same ground in more detail plus
> scripting and batch options.

---

## 1. Obtaining Sample Data

For a complete, real-world sample dataset to explore, it is highly recommended to download the official `test_cavity` case from Git using:
```bash
git clone https://github.com/openptv/test_cavity
```

You can then launch the OpenPTV2 GUI directly pointing to this folder:
```bash
uv run openptv2-gui ./test_cavity
```

*(Note: A small mock version of this dataset is also pre-included inside your cloned repository root under `test_data/test_cavity` for running internal unit tests.)*

---

## 2. Programmatic Scripting Tutorial

Here is a step-by-step walk-through of loading calibration parameters, performing particle detection, matching multi-camera correspondences, and tracking particles in 3D using Python.

### Step 1: Import OpenPTV2 and Check Runtime Info
```python
import openptv2

# Verify that we are running the compiled Cython binary library
info = openptv2.get_runtime_info()
print(f"Engine: {info['engine']}")
print(f"Compiled (Cython): {info['compiled']}")

assert info["compiled"] is True, "Warning: Running in uncompiled mode!"
```

### Step 2: Load Calibration Parameters
To map 2D camera pixels to 3D physical coordinates, we load the calibration parameters.

```python
from openptv2.calibration import Calibration
import numpy as np

# Load calibration files for a camera
cal = Calibration()
cal.from_file(
    ori_file="test_data/test_cavity/cal/cam1.ori",
    addpar_file="test_data/test_cavity/cal/cam1.addpar",
)

print("Camera Position (3D physical):", cal.get_pos())
print("Camera Angles (rad):", cal.get_angles())
```

### Step 3: Detect Targets (2D Segmentation)
Identify particles in each camera's raw TIFF images.

```python
from openptv2.segmentation import detect_targets
import skimage.io

# Load camera frame
img = skimage.io.imread("test_data/test_cavity/img/cam1_10000.tif")

# Detect particles with a threshold of 10
targets = detect_targets(img, threshold=10)

print(f"Detected {len(targets)} particle targets.")
for i, t in enumerate(targets[:3]):
    print(f"Target {i}: Pixel x={t.x:.2f}, y={t.y:.2f}, Area={t.p_n}px")
```

### Step 4: Multi-Camera Correspondence (Epipolar Matching)
Combine 2D targets from all 4 cameras to find 3D physical coordinate correspondences.

```python
from openptv2.correspondence import establish_correspondences

# Assume we have target lists for all four cameras: targets1, targets2, targets3, targets4
# and their respective calibrations loaded in list: cals

# correspondences = establish_correspondences(
#     [targets1, targets2, targets3, targets4],
#     cals,
#     ptv_params
# )
```

### Step 5: Run 3D Tracking over several frames
Use the batch runner (the same engine the GUI calls). From the repository root:

```bash
# Detection + correspondences, then tracking, on frames 10000–10001
uv run python -m openptv2.batch.pyptv_batch --workdir=./test_data/test_cavity --first=10000 --last=10001 --mode=sequence
uv run python -m openptv2.batch.pyptv_batch --workdir=./test_data/test_cavity --first=10000 --last=10001 --mode=tracking
```

Trajectories are written to `test_data/test_cavity/res/` as `ptv_is.*` files.
For the full Python API (loading calibrations, driving the pipeline from a
script), see the [batch processing tutorial](tutorials/batch_processing.md).

---

## 3. First Steps with the GUI

The modern OpenPTV2 GUI provides interactive visual parameter configuration, target threshold adjustments, calibration optimization, and live tracking preview.

### Step 1: Launch the GUI
Run the command-line shortcut in your terminal (with activated virtual environment or prepended by `uv run`):

```bash
# Launch the main TraitsUI/Chaco interface
uv run openptv2-gui -w ./test_data/test_cavity
```

### Step 2: Initialize parameters
1. Once the GUI opens, select **Start → Init / Reload** from the top menu bar.
2. This loads the calibrations, image paths, and tracking settings specified in the configuration directory.
3. Check the command-line log output to ensure parameters load cleanly:
   ```text
   Read all the parameters and calibrations successfully
   ```

### Step 3: Run Particle Detection Preview
1. Select **Preprocess → Image coord**.
2. The GUI executes particle detection algorithms on the current frame.
3. Camera display tabs will populate with blue cross markers representing successfully segmented particles.

### Step 4: Run Tracking Sequence
1. Select **Tracking → Tracking without display**.
2. The tracker runs multi-camera tracking.
3. You can watch the real-time link counter updating in the status panel.

---

## 4. First Steps with Command-Line Batch Processing

If you are running large datasets and do not want to use the GUI, run the batch processing script `pyptv_batch`:

```bash
# Process frames 10000 to 10005 using the YAML configuration
uv run pyptv_batch --workdir=./test_data/test_cavity --first=10000 --last=10005
```

This runs detection, correspondences, and tracking, exporting the resulting tracked trajectories to the experimental output directory.

---

## 5. High-Performance Parallel Processing

OpenPTV2 includes built-in multi-core parallel processing to significantly accelerate image pre-processing and target detection (Approach C). You can configure and run parallel processing in three ways:

### A. Via the GUI
1. Launch the GUI: `uv run openptv2-gui -w ./test_data/test_cavity`
2. Select **Parameters → Main** from the top menu.
3. Select the **Sequence** tab.
4. Check **Parallel Pre-processing** and specify the **Number of workers** (e.g., `4`, or `0` for auto-detecting CPU cores).
5. Click **OK** to save. When you select **Tracking → Track Sequence**, OpenPTV2 will automatically process the raw images and segment targets in parallel.

### B. Via Environment Variables (CLI Batch)
Before running the `pyptv_batch` utility, set the following environment variables to activate parallel processing:
```bash
# Enable parallel pre-processing
export OPENPTV_PARALLEL_PREPROCESS=True

# (Optional) Specify number of parallel worker processes (defaults to CPU core count)
export OPENPTV_NUM_WORKERS=4

# Run batch sequence
uv run pyptv_batch --workdir=./test_data/test_cavity --first=10000 --last=10004
```

### C. Parallel Batch Chunking Script
You can also run sequence chunk-level parallelization across cores using the specialized `pyptv_batch_parallel` script, which divides the frame sequence into equal chunks and processes them concurrently:
```bash
# Process frames 10000 to 10004 on 4 cores concurrently
uv run python -m openptv2.batch.pyptv_batch_parallel test_data/test_cavity/parameters_Run1.yaml 10000 10004 4 --mode sequence
```

### Which one is faster? (measured)

Real recording (wp2, four cameras in one splitter image per frame), 18-core Mac, sequence step only (detection + stereo matching):

| Way | Frames | Serial | Parallel |
|---|---|---|---|
| C. `pyptv_batch_parallel`, chunks in processes | 120 | 15.1 s | 5.2 s (4 processes), 3.3 s (8), 2.4 s (16) |
| A/B. parallel pre-processing, detection in processes | 60 | 8.2 s | 3.6 s (4 workers; 8 workers do not help) |

Detection is only about a third of the sequence time (stereo matching is the rest and already uses threads), so **C is the one to use**: it
parallelises whole frames. Both give exactly the same targets and correspondences as the serial run. The number of processes should not
exceed the cores; beyond that the gain stops (start-up of each process, and the zarr writes).

