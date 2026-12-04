# Going past 20,000 targets per camera: what stops us today

Status: plan only, nothing implemented. Written 2026-12-04, from comparing
openptv2 with liboptv's `feature/dynamic-max-targets` branch (0.4.0rc2,
`../openptv/docs/dynamic_memory.md`), which removed its fixed limits and was
measured up to 262,144 targets per camera.

The two bugs that hit dense scenes first are fixed on
`fix/port-liboptv-search-and-missing-frame`:

- the window search in tracking skipped the first targets of a window from
  8,190 targets on;
- a frame missing from the store took another frame's particles.

What is left, in the order a dense run would hit it:

## 1. Detection stops at 10,000 targets per image, silently

`openptv2.segmentation.target_recognition` calls `targ_rec_fast(...,
max_targets=10000)`. When the buffer is full, `targ_rec_fast`
(`algorithms/track_kernels_batch.py`, `if n_targets >= max_targets: break`)
stops. You get the first 10,000 in scan order (the top of the image) and no
warning. The batch sequence uses this wrapper (`gui/ptv.py`,
`py_sequence_loop`), and so do calibration and the GUI.
`detect_targets_batch_parallel` doesn't have the limit (it sizes the buffer
from the image area).

Fix: size the buffer from the data, as liboptv's `targ_rec_alloc` does (grow
it, or start from the image area like the batch path), and warn if a limit is
ever reached.

Check: a synthetic image with more than 10,000 blobs gives all of them.

## 2. Tracker frame buffers are sized from particle counts, not target counts

`tracker._estimate_max_targets` sizes `Frame(num_cams, max_targets)` from the
largest number of *particles* in the run, times 1.5. Each camera has its
*targets* too, and there are usually more targets than particles (ghosts,
targets seen by only one camera). `Frame.read` raises `ValueError` when a
camera has more targets than `max_targets`. So a run can stop on a frame whose
target count is above 1.5 × the largest particle count.

Fix: also take the largest target count per camera from the store, or let
`Frame` grow (liboptv: `frame_ensure_capacity`).

## 3. Epipolar candidates: 200 per target, cut in scan order, fixed memory

`correspondences.match_pairs` keeps at most `MAXCAND` = 200 candidates per
target and camera pair, and stops at the 200th it meets in x order, whatever
their quality. A warning is printed. liboptv now has no limit by default, and
an optional limit (`set_candidate_limit(n)`) that keeps the best `n` by
`corr/dist`.

The candidate arrays (`allocate_adjacency_arrays`) are three arrays of shape
(cams, cams, N, 201), whatever the number of candidates found. By arithmetic
(not measured): 4 cameras, 20 bytes per slot, about 64 KB per target
allocated. Only the upper triangle is written, so about 24 KB per target is
used: 0.5 GB at 20,000 targets, 3.4 GB at 142,000. liboptv stores the
candidates found, about 20 bytes each, and matched 142,049 targets per camera
in 0.6 GB.

Fix: store candidates as they're found (one flat array per camera pair plus
offsets per target, CSR style), and cut by quality when a limit is given.

Check: same cliques as now on the existing correspondence tests. At 20k, 50k
and 142k simulated targets: memory, time, and the share of true particles
found, compared with liboptv's table in `dynamic_memory.md`.

## 4. More than 80 link candidates per particle: first 80 kept, not best 80

The compiled tracking kernels (`algorithms/track_kernels_corr.py`,
`if inlist < POSI_K`) drop link candidates after the 80th, even if a later one
is better. Only the best is used, so this changes a result only when there are
more than 80. That takes wide search windows, which dense scenes tend to need.
liboptv keeps the best 80.

Fix: when the list is full, replace the worst entry if the new one is better.

## Order

1 and 2 first: they're small, and today they cut or stop dense runs. Then 3,
the largest piece, which needs a measured comparison before and after. 4 can
go with any of them.
