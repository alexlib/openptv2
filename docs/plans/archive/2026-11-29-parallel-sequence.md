# Parallel sequence step (detection and matching): what exists, what was broken (2026-11-29)

Question: can openptv2 detect in parallel, and what is openptv-cloud doing with it? Measured on real wp2 (four cameras per splitter image),
18-core Mac, with `python -m openptv2.batch.pyptv_batch[_parallel]`.

## What exists

| Level | How | Default |
|---|---|---|
| matching, camera pairs | threads (`openptv2.thread_pool`), compiled kernels without the GIL | on |
| detection, frames | `ptv.parallel_preprocess` / `OPENPTV_PARALLEL_PREPROCESS`, `OPENPTV_NUM_WORKERS` (process pool) | off |
| sequence, frame chunks | `pyptv_batch_parallel` (processes, each runs detection + matching on its chunk) | not used by `openptv2-batch` |
| tracking | `tracking_chunked` (`trackcorr` only; `two_phase` stays serial) | off |

openptv-cloud runs one `pyptv_batch` process per chunk container (so a multi-vCPU container uses one core for the frame loop), and
`track_workers` is ignored for `two_phase`.

## Measured

Sequence step, 120 frames: serial 15.1 s; `pyptv_batch_parallel` 5.2 s (4 processes), 3.3 s (8), 2.4 s (16). Detection alone takes about
0.05 s per frame, matching about 0.09 s, so parallel detection alone is limited to about 1.5x (measured 2.3x on 60 frames because the
following matching also uses the processes: 8.2 s to 3.6 s with 4 workers). Free-threading is not needed for any of this (see
`docs/cloud-batch.md`): processes already scale.

## What was broken (fixed in the same PR)

1. `parallel_preprocess` crashed on splitter images (the worker read one image per camera).
2. It wrote the targets through the legacy `ZarrFrameStore`, whose frame names are not zero-padded: for frames below 100000 the
   targets were stored where `RunStore` never looks. The tests passed because their frame numbers have 5 to 7 digits and only
   read through the legacy store.
3. `RunStore` created some groups (`rcm`, `quality`, `obs`, `psigma`, aligned positions) without the race-safe helper; with 16 chunk
   processes one chunk failed ("A group exists in store") and its frames were missing.

## Found and fixed afterwards

The shared image reader (`_frame_image_name`) fell back to a fuzzy name search. When the image of one frame was missing, a name such as
`cam1.10000` ended up matching `cam1*` and the reader returned another frame's image, or a `_targets` file: silent substitution of data.
Fuzzy matches must now name the frame and cannot be non-image files (PR "strict image lookup"). The test of the parallel worker that
removes one image works again without removing every image of the camera.
