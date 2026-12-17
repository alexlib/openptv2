# Changelog

All notable user-facing changes to **OpenPTV2**, in plain language.

## Unreleased

### The retired trackers are removed

* The code of the trackers retired in 2026-11 is deleted: the `unified`, `4be`/`four_be`, `hybrid_deltat_3d`/`multi_deltat_3d` and
  `holistic` plugins, and the modules only they used (`tracking_presets`, `tracking_probe`, `tracking_estimator`), about 3,700 lines.
  Three trackers remain: `two_phase` (default), `trackcorr` and `fast_3d`; `track.holistic_rounds` adds the merged-blob loop to
  `two_phase`.
* Nothing changes for a YAML or script that names an old tracker: as before, it runs on the nearest kept tracker with a warning
  (`unified`, `holistic` -> `two_phase`, `holistic` with two merged-blob rounds; `4be`, `hybrid_deltat_3d`, `multi_deltat_3d`,
  `splitter_tracking` -> `fast_3d`).
* The unreferenced notebook `notebooks/marimo_ui_parameters.py` (replaced by the parameters notebook of the GUI) is removed.

## 0.6.1 (2026-11-29)

Fixes the parallel sequence step and the trajectory ROI, adds Python 3.14 wheels, and speeds up the spatial consensus. Nothing in the
default results changes except where a bug is named below.

### Wheels: Python 3.14 and free-threaded 3.14t

* The release now builds `cp314` and the free-threaded `cp314t` wheels (Linux, Windows, macOS arm64) next to `cp311` to `cp313`. The
  compiled modules declare themselves free-threading compatible, so importing them does not switch the GIL back on. The free-threaded
  tests skip on normal builds and have not been run on a real `cp314t` interpreter yet. `cp313t` is not built (cibuildwheel 4.x does not
  support it). See `docs/developer_guide/free_threading.md`.

### Trajectory ROI: the legacy tracker found no links (fixed)

* With a trajectory ROI (`trajectory_roi.json`, drawn in the GUI) the sequence step removed the points outside it and renumbered the rest,
  but left the stored targets pointing at the row numbers of the unfiltered list. The legacy `trackcorr` follows those pointers: on
  `test_cavity` it linked 1 of 660 particles (2078 of 2094 pointers wrong), while `two_phase` and `fast_3d`, which work from 3D positions,
  still linked: switching the tracker in the GUI looked like a broken tracker. The pointers are now re-synchronised after the ROI is applied
  (all three places that apply it), and the re-matching path (`match_correspondences_batch_parallel`, used when targets already exist) now
  applies the ROI as well; before, it ignored it, so the same folder gave different data depending on the path.

### Benchmarking: Sobol sensitivity

* New `openptv2.benchmarking.sensitivity` (`saltelli_sample`, `sobol_indices`; scipy only): which parameters move a scalar result. Study of the
  differentiable-PTV branch with the first uses: `docs/plans/archive/2026-11-29-differentiable-ptv-study.md`. Finding: the acceleration kurtosis is
  not a usable tuning target (uncorrelated with the true error); on the 4x benchmark only `vfc_gate` moves `two_phase`'s error.

### A missing frame image is an error, not another frame's image

* The image lookup (`_frame_image_name`) fell back to a fuzzy name search: for `cam1.10000` it matched `cam1*` and returned
  `cam1.10001` (or its `_targets` file), and the frame-number prefix `0001` matched `00010001.tif`. A missing image was thus replaced silently
  by a neighbour's image. Every fuzzy match must now name this frame (digit run equal to the frame number, a longer number does not
  count) and can never be a `_targets`, `.txt`, `.json`... file. Timestamp-suffixed names (`00010001_0000...tiff`) and case-insensitive
  names still match.

### Parallel sequence step: fixes

* `ptv.parallel_preprocess` (detection in worker processes) now reads the images like the serial loop. It crashed on splitter images
  (`cannot reshape array of size 1048576 into shape (512,512)`) and ignored the native Zarr images and the masks. It also wrote the
  targets with frame names that `RunStore` does not look for when the frame number has fewer than 6 digits (`frame_1` against
  `frame_000001`), so the sequence loop that follows found no targets. Serial and parallel runs now give identical correspondences
  (checked on real wp2, 60 frames; 8.2 s to 3.6 s with 4 workers).
* `RunStore` no longer fails when two worker processes write the first array of `rcm`, `quality`, `obs`, `psigma` or the aligned
  group at the same moment ("A group exists in store"; seen with 16 chunk processes of `pyptv_batch_parallel`, one chunk lost).
  Measured on 120 real frames: 15.1 s serial, 5.2 s (4 processes), 3.3 s (8), 2.4 s (16).

### Spatial consensus: faster

* The neighbourhood step of the spatial consensus (`vfc_mode`) is now a compiled kernel (`algorithms/consensus_kernels.py`, grid
  search and quickselect) with a vectorised numpy fallback when the build is interpreted. The results are the same; with
  `vfc_mode: pre` the tracker takes 1.2 to 1.5 times the plain tracker's time (it was 2.3 to 3 times). Benchmark, 2x density:
  plain 4.0 s, with the consensus 5.8 s (before: 12.0 s).

### Holistic loop: brightness check for births (opt-in)

* New option `track.holistic_birth_bright` (YAML only, default off): a birth whose camera views differ in brightness by
  more than this width (natural log, each camera divided by its own typical brightness) is dropped. On the truth
  benchmarks it cuts the wrong births by about half and the velocity error by 4 to 11 % (0.3 to 2 points less yield);
  on real wp2 the effect is marginal, so it stays off. `merge_post.birth_points(..., brightness_width=...)` is the
  library form. Study and negative results: `docs/plans/archive/2026-11-29-hidden-partners-pairs-over-time.md`.

### Camera-subset alignment (opt-in)

* New option `track.align_4cam` (`--align-4cam`, GUI: Tracking Parameters → Pipeline), default **off**, for every tracker. It removes the sideways jump between the 3-camera and the 4-camera position of a particle that a small calibration error causes. 4-camera positions are not changed. See [Camera-subset alignment](docs/camera-subset-alignment.md).
* The aligned positions are stored in a separate array (`correspondences_aligned/`); the measured positions are never overwritten. `RunStore.read_correspondences(frame, raw=True)` returns the measured ones.
* Two options that the same work added, both off by default: `refine_merged(align_4cam=...)` and `log_brightness_from_arrays(mask_shared=...)`.
