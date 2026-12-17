# Going past 20,000 targets per camera: what stops us today

> **Status 2026-12-17:** Items 1–4 done (#70). Open: the 2-D grid for the epipolar scan; see the [open-work plan](2026-12-17-open-work.md), section 4.

Status (2026-12-04, branch `feat/beyond-20k-targets`): items 1-4 done; the
candidate limit of item 3 is the best 200 by quality, with a note on when to
reconsider no limit. Written 2026-12-04, from comparing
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

**Done** (f28e33a4): 40,000 spots give 40,000 targets (10,000 before).

## 2. Tracker frame buffers are sized from particle counts, not target counts

`tracker._estimate_max_targets` sizes `Frame(num_cams, max_targets)` from the
largest number of *particles* in the run, times 1.5. Each camera has its
*targets* too, and there are usually more targets than particles (ghosts,
targets seen by only one camera). `Frame.read` raises `ValueError` when a
camera has more targets than `max_targets`. So a run can stop on a frame whose
target count is above 1.5 × the largest particle count.

Fix: also take the largest target count per camera from the store, or let
`Frame` grow (liboptv: `frame_ensure_capacity`).

**Done** (704ce83c): the largest target count is taken too, from the array
shapes (`RunStore.num_targets`). `Frame` still has fixed buffers sized once
per run; particles added while tracking fit in the 1.5 margin.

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

**Done, storage and speed** (16e2615b, c8bea441, a67fac10), measured with
`bench/limits/dense_matching.py` (random points, 4 cameras of
test_data/tracking_synthetic, 0.1 px noise, 0.5 px band, macOS arm64); the
matches are identical before and after in all 9 scenes tried:

| Targets per camera | Time before | after | Memory growth before | after | Found |
|---|---|---|---|---|---|
| 4,000 | 0.36 s | 0.05 s | 104 MB | 13 MB | 0.994 |
| 20,000 | 7.3 s | 0.41 s | 507 MB | 71 MB | 0.981 |
| 40,000 | 30.2 s | 1.24 s | 1010 MB | 242 MB | 0.962 |

- Candidates are stored as found (CSR: flat arrays plus an offset per
  target).
- The candidate search reads typed arrays: it went through Python for each
  element and was nearly all of the time.
- `four_camera_matching` checks cameras 2-3 before going over camera 4
  (liboptv 2b08c1b); it matters with long candidate lists (6 px band: 2.27 ->
  1.34 s at 1,500 targets).

**Decided: (b), the best 200 by quality** (2026-12-04). `MAXCAND` = 200
used to cut a list at the 200th candidate in x order, whatever its quality.
Now the best 200 by `corr/dist` are kept, in x order;
the YAML key `criteria.candidate_limit` changes the number (at least 2;
`null` removes the limit) and every run applies it;
`openptv2.algorithms.correspondences.set_candidate_limit(n)` does the same
for direct library use. Lists of fewer than 200 are
untouched, so the scenes above give the same matches. On the 6 px band scene
(1,500 targets, up to 65 candidates, perfect calibration) the limit hardly
matters for accuracy: 0.999 of the particles are found with no limit and
with the best 20, 10 or 5, and the run takes 1.42, 0.18, 0.07 and 0.06 s.

Why not (a), no limit by default, as liboptv: it is never faster, as a limit
can only remove work, and the 4-camera search costs about the product of the
list lengths, so an over-wide band could make a frame take hours. It found no
more particles in liboptv's measurement either (142,049 targets per camera,
60 mm deep, 1 px band, limit keeping the best by quality):

| Limit | Time | Particles found |
|---|---|---|
| none | 650 s | 0.911 |
| best 200 | 623 s | 0.911 |
| best 50 | 100 s | 0.802 |

**When to reconsider (a).** The limit loses a particle only when its true
partner has more than 200 candidates ahead of it in quality. That happens
when `corr/dist` ranks badly, not because lists are long:

- a systematic calibration error (or an imperfect refraction model) puts the
  true partner farther from the epipolar line than ghosts that happen to lie
  on it, so distance to the line no longer picks it out;
- overlapping particle images in dense frames make sizes and brightness
  unreliable, so the size/brightness part of `corr` doesn't either.

Check it when both of these hold on real data:

1. the warning that candidate lists reached the limit is common, on a setup
   whose calibration is believed good and whose band is not wider than the
   calibration error requires;
2. a sample of frames run with `criteria.candidate_limit: null` finds clearly
   more particles (quadruplets, and tracks after tracking) than with the
   default.

If both hold, the next step is to look at the ranking (calibration, the
weight of distance against size and brightness), with no limit as the
stopgap, since it costs run time.

**Next for speed.** The candidate search scans every target in the x-range
of an epipolar segment, so its cost grows with the square of the density
(0.41 s at 20k, 1.24 s at 40k). A 2-D grid over each camera's targets would
make it linear.

## 4. More than 80 link candidates per particle: first 80 kept, not best 80

The compiled tracking kernels (`algorithms/track_kernels_corr.py`,
`if inlist < POSI_K`) drop link candidates after the 80th, even if a later one
is better. This changes a result only when there are more than 80, which
takes wide search windows, as dense scenes tend to need. The best entry is
used, and openptv2's loser retry falls back on the rest of the list, so which
80 are kept matters more here than in liboptv, which keeps the best 80.

Fix: when the list is full, replace the worst entry if the new one is better.

**Done** (21c42cae): one helper, `_register_link_candidate`, in all six
places. Up to 80 candidates nothing changes.

## Order

1 and 2 first: they're small, and today they cut or stop dense runs. Then 3,
the largest piece, which needs a measured comparison before and after. 4 can
go with any of them.
