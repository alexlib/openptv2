# Changelog

All notable user-facing changes to **OpenPTV2**, in plain language.

## Unreleased

### Spatial consensus: faster

* The neighbourhood step of the spatial consensus (`vfc_mode`) now works on flat arrays with partial sorts instead of padded
  blocks. The results are the same; the tracker with `vfc_mode: pre` runs about 1.5 times faster (2x density benchmark:
  12.0 s to 8.1 s; plain `two_phase` 4.4 s).

### Holistic loop: brightness check for births (opt-in)

* New option `track.holistic_birth_bright` (YAML only, default off): a birth whose camera views differ in brightness by
  more than this width (natural log, each camera divided by its own typical brightness) is dropped. On the truth
  benchmarks it cuts the wrong births by about half and the velocity error by 4 to 11 % (0.3 to 2 points less yield);
  on real wp2 the effect is marginal, so it stays off. `merge_post.birth_points(..., brightness_width=...)` is the
  library form. Study and negative results: `docs/plans/2026-11-29-hidden-partners-pairs-over-time.md`.

### Camera-subset alignment (opt-in)

* New option `track.align_4cam` (`--align-4cam`, GUI: Tracking Parameters → Pipeline), default **off**, for every tracker. It removes the sideways jump between the 3-camera and the 4-camera position of a particle that a small calibration error causes. 4-camera positions are not changed. See [Camera-subset alignment](docs/camera-subset-alignment.md).
* The aligned positions are stored in a separate array (`correspondences_aligned/`); the measured positions are never overwritten. `RunStore.read_correspondences(frame, raw=True)` returns the measured ones.
* Two options that the same work added, both off by default: `refine_merged(align_4cam=...)` and `log_brightness_from_arrays(mask_shared=...)`.
